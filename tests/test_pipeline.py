"""A pipeline over real HTTP endpoints with independently loaded ClickHouse data directories."""

import json
import shutil
import socket
import subprocess
import time
from contextlib import ExitStack, contextmanager
from urllib.request import urlopen

import pytest

from clickhouse_llm.cli import main
from clickhouse_llm.load import clickhouse_binary, load_gguf, run_clickhouse
from clickhouse_llm.pipeline import Pipeline, load_stage
from clickhouse_llm.sql import RecursiveSQL

from conftest import REPO, write_moe_gguf, write_qwen_gguf

pytestmark = pytest.mark.skipif(shutil.which("clickhouse") is None, reason="clickhouse not installed")


@contextmanager
def server(db):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = db / "server.xml"
    config.write_text(f"""<clickhouse>
    <path>{db}/</path>
    <listen_host>127.0.0.1</listen_host>
    <http_port>{port}</http_port>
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
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.mark.parametrize("arch", ["granitemoe", "qwen3", "qwen3moe"])
def test_pipeline_matches_single_node(arch, tmp_path, capsys):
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
    expected_text, = json.loads(run_clickhouse(
        full, "SELECT toValidUTF8(llm_detokenize('m', llm_generate('m', llm_chat('m', 'ab'), 3))) FORMAT JSONCompactEachRow",
    ))
    capsys.readouterr()

    with ExitStack() as stack:
        urls = [stack.enter_context(server(db)) for db in dbs]
        pipeline = Pipeline("m", urls)
        assert pipeline.generate(prompt, 5) == expected
        args = ["generate", "ab", "--model", "m", "--max-tokens", "3"]
        for url in urls:
            args.extend(["--stage", url])
        assert main(args) == 0
        assert capsys.readouterr().out == expected_text + "\n"
        with pytest.raises(ValueError, match="starting at layer 0"):
            Pipeline("m", urls[::-1])
        with pytest.raises(ValueError, match="pipeline ends at layer"):
            Pipeline("m", urls[:1])
