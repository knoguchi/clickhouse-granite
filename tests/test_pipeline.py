"""Distributed SQL over independently loaded ClickHouse shards."""

import json
import shutil
import socket
import subprocess
import time
from contextlib import ExitStack, contextmanager
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from clickhouse_llm.cli import main
from clickhouse_llm.distributed_sql import DistributedSQL
from clickhouse_llm.load import clickhouse_binary, load_gguf, load_stage, run_clickhouse
from clickhouse_llm.sql import RecursiveSQL

from conftest import REPO, write_moe_gguf, write_qwen_gguf

pytestmark = pytest.mark.skipif(shutil.which("clickhouse") is None, reason="clickhouse not installed")


@contextmanager
def server(db):
    with socket.socket() as http, socket.socket() as tcp:
        http.bind(("127.0.0.1", 0))
        tcp.bind(("127.0.0.1", 0))
        port, native_port = http.getsockname()[1], tcp.getsockname()[1]
    config = db / "server.xml"
    config.write_text(f"""<clickhouse>
    <path>{db}/</path>
    <listen_host>127.0.0.1</listen_host>
    <http_port>{port}</http_port>
    <tcp_port>{native_port}</tcp_port>
    <background_schedule_pool_size>16</background_schedule_pool_size>
    <background_buffer_flush_schedule_pool_size>4</background_buffer_flush_schedule_pool_size>
    <background_message_broker_schedule_pool_size>4</background_message_broker_schedule_pool_size>
    <background_distributed_schedule_pool_size>4</background_distributed_schedule_pool_size>
    <logger><level>warning</level><log>{db}/server.log</log></logger>
    <users><default><password/><networks><ip>127.0.0.1</ip></networks>
    <profile>default</profile><quota>default</quota></default></users>
    <profiles><default/></profiles>
    <quotas><default/></quotas>
</clickhouse>""")
    url = f"http://127.0.0.1:{port}/"
    with (db / "server-output.log").open("w") as log:
        process = subprocess.Popen(
            [clickhouse_binary(), "server", f"--config-file={config}"],
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 15
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(url + "ping", timeout=1) as response:
                        assert response.read() == b"Ok.\n"
                    break
                except OSError:
                    time.sleep(0.05)
            else:
                pytest.fail((db / "server-output.log").read_text() + (db / "server.log").read_text())
            yield url, f"127.0.0.1:{native_port}"
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def query(url, sql):
    with urlopen(Request(url, sql.encode()), timeout=40) as response:
        return response.read().decode()


def stepwise_tokens(url, sql, prompt, limit):
    """Check the same shard SQL on stock versions with explicitly advanced working rows."""
    state_columns = (
        "kind String, layer Int32, t UInt32, pos UInt32, token UInt32, "
        "x Array(Float32), v Array(Float32), lim UInt32"
    )
    url += "?session_id=explicit_test_steps"
    query(url, f"CREATE TEMPORARY TABLE r ({state_columns}) ENGINE = Memory")
    query(url, f"CREATE TEMPORARY TABLE next_step ({state_columns}) ENGINE = Memory")
    query(url, f"INSERT INTO r WITH {sql.hyper()} {sql._anchor(prompt, limit)}")
    generated = []
    for _ in range((limit + 1) * 8):
        query(url, f"INSERT INTO next_step WITH {sql.hyper()} {sql.step()}")
        generated += [
            json.loads(line)
            for line in query(
                url, f"WITH {sql.hyper()} SELECT r.pos, r.token FROM next_step AS r "
                f"WHERE {sql._generated(limit)} FORMAT JSONCompactEachRow",
            ).splitlines()
        ]
        if query(url, "SELECT count() FROM next_step WHERE kind = 'x'").strip() == "0":
            return [token for _, token in sorted(generated)]
        query(url, "TRUNCATE TABLE r")
        query(url, "INSERT INTO r SELECT * FROM next_step")
        query(url, "TRUNCATE TABLE next_step")
    pytest.fail("Distributed layer computation did not finish")


@pytest.mark.parametrize("arch", ["granitemoe", "qwen3", "qwen3moe"])
def test_pipeline_matches_single_node(arch, tmp_path):
    prompt = [146, 28, 93, 114]
    gguf = tmp_path / "tiny.gguf"
    ranges = [(0, 2), (2, 3), (3, 4)] if arch == "qwen3" else [(0, 1), (1, 2)]
    if arch == "granitemoe":
        write_moe_gguf(gguf)
    else:
        write_qwen_gguf(gguf, moe=arch == "qwen3moe", n_layer=ranges[-1][1])
    schema = (REPO / "sql" / "schema.sql").read_text()
    dbs = [tmp_path / f"stage-{index}" for index in range(len(ranges))]
    full = tmp_path / "full"
    for db in [*dbs, full]:
        run_clickhouse(db, schema)
    for index, (db, (start, end)) in enumerate(zip(dbs, ranges, strict=True)):
        if index == 0:
            main(["load-stage", str(gguf), "--db", str(db), "--model", "m",
                  "--start", str(start), "--end", str(end)])
        else:
            load_stage(gguf, db, "m", start, end)
        for table in ("ffn_neurons", "router", "weights", "vectors"):
            layers = run_clickhouse(db, f"SELECT DISTINCT layer FROM {table} WHERE layer >= 0 FORMAT TSV")
            assert set(map(int, layers.split())) == set(range(start, end))
        if start:
            assert run_clickhouse(db, "SELECT count() FROM vocab FORMAT TSV").strip() == "0"
        if end != ranges[-1][1]:
            assert run_clickhouse(db, "SELECT count() FROM unembed FORMAT TSV").strip() == "0"

    load_gguf(gguf, full, "m")
    expected, = json.loads(run_clickhouse(
        full, RecursiveSQL("'m'").tokens_select(prompt, 5) + " FORMAT JSONCompactEachRow",
    ))
    with ExitStack() as stack:
        servers = [stack.enter_context(server(db)) for db in dbs]
        url = servers[0][0]
        hosts = "'" + ",".join(address for _, address in servers) + "'"
        sql = DistributedSQL("'m'", hosts)
        assert stepwise_tokens(url, sql, prompt, 5) == expected

        try:
            supports_recursive_broadcast = query(url, f"""WITH RECURSIVE route AS (
                SELECT toUInt32(0) AS boundary
                UNION ALL
                SELECT stage.layer_end
                FROM remote({hosts}, 'default', 'llm_pipeline_stages') AS stage
                GLOBAL INNER JOIN (SELECT boundary FROM route) AS previous ON stage.layer_start = previous.boundary
            )
            SELECT max(boundary) FROM route SETTINGS max_recursive_cte_evaluation_depth = 5""")
        except HTTPError as error:
            assert "TOO_DEEP_RECURSION" in error.read().decode()
        else:
            assert int(supports_recursive_broadcast.strip()) == ranges[-1][1]
            assert json.loads(query(url, sql.tokens_select(prompt, 5) + " FORMAT JSONCompactEachRow")) == [expected]
