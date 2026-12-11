"""Exercise repeat setup against real ClickHouse nodes."""

import os
import shutil
import socket
import subprocess
from contextlib import ExitStack
from pathlib import Path

import pytest

from conftest import REPO, write_moe_gguf


def four_available_ports():
    for _ in range(20):
        with ExitStack() as stack:
            first, *others = [stack.enter_context(socket.socket()) for _ in range(4)]
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            if port > 65532:
                continue
            try:
                for offset, other in enumerate(others, 1):
                    other.bind(("127.0.0.1", port + offset))
            except OSError:
                continue
            return port
    pytest.fail("Could not find four consecutive local ports")


@pytest.mark.skipif(not shutil.which("clickhouse") or not shutil.which("uv"), reason="needs ClickHouse and uv")
def test_setup_resumes_and_reuses_loaded_nodes(tmp_path):
    gguf = tmp_path / "tiny.gguf"
    write_moe_gguf(gguf)
    cluster = tmp_path / "cluster"
    wrapper_dir = tmp_path / "bin"
    wrapper_dir.mkdir()
    wrapper = wrapper_dir / "clickhouse"
    wrapper.write_text("""#!/bin/sh
if [ "${FAIL_SECOND_NODE:-}" = 1 ] && [ "$1" = local ] && [ "$3" = "$CLUSTER_DIR/stage-1" ]; then
    exit 42
fi
if [ "${FAIL_SERVER_START:-}" = 1 ] && [ "$1" = server ]; then
    echo "Simulated failure before the ClickHouse logger starts" >&2
    exit 73
fi
exec "$REAL_CLICKHOUSE" "$@"
""")
    wrapper.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{wrapper_dir}{os.pathsep}{os.environ['PATH']}",
        "REAL_CLICKHOUSE": str(Path(shutil.which("clickhouse")).absolute()),
        "CLUSTER_DIR": str(cluster),
        "BASE_HTTP_PORT": str(four_available_ports()),
    }

    def run_script(name, *args, **overrides):
        return subprocess.run(
            ["bash", str(REPO / "scripts" / name), *args], cwd=REPO,
            env=env | overrides, capture_output=True, text=True, timeout=180,
        )

    def setup(*args, **overrides):
        return run_script("setup_cluster.sh", *args, **overrides)

    def succeeds(*args):
        result = setup(*args)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    args = (str(gguf), "2")
    try:
        unconfigured = run_script("demo_granite.sh")
        assert unconfigured.returncode != 0
        assert "scripts/setup_cluster.sh models/granite-" in unconfigured.stderr

        interrupted = setup(*args, FAIL_SECOND_NODE="1")
        assert interrupted.returncode == 42, interrupted.stdout + interrupted.stderr
        loaded = cluster / "stage-0" / ".loaded"
        first_load = loaded.stat().st_mtime_ns
        assert not (cluster / "cluster.tsv").exists()
        startup_failure = setup(*args, FAIL_SERVER_START="1")
        assert startup_failure.returncode == 1, startup_failure.stdout + startup_failure.stderr
        assert "Reusing loaded data" in startup_failure.stdout
        assert "(exit 73)" in startup_failure.stderr
        assert "Simulated failure before the ClickHouse logger starts" in startup_failure.stderr
        assert not (cluster / "stage-0" / "server.err.log").exists()

        assert "Reusing loaded cluster" in succeeds(*args)
        assert loaded.stat().st_mtime_ns == first_load

        pid_file = cluster / "stage-0" / "server.pid"
        pid = pid_file.read_text()
        assert "Reusing loaded cluster" in succeeds(*args)
        assert pid_file.read_text() == pid
        changed = setup(*args, "--baseline")
        assert changed.returncode != 0
        assert "Setup arguments differ" in changed.stderr

        succeeds("stop")
        succeeds("stop")
        demo = run_script("demo_granite.sh", "ab", "3")
        assert demo.returncode == 0, demo.stdout + demo.stderr
        assert "Granite:" in demo.stdout
        assert loaded.stat().st_mtime_ns == first_load
        assert pid_file.is_file()

        first_native = int(env["BASE_HTTP_PORT"]) + 2

        def native_query(port, query):
            return subprocess.check_output(
                [wrapper, "client", "--host", "127.0.0.1", "--port", str(port), "--query", query],
                text=True, env=env, timeout=60,
            ).strip()

        def select_queries(port):
            return int(native_query(port, "SELECT value FROM system.events WHERE event = 'InitialSelectQuery'"))

        first_before = select_queries(first_native)
        second_before = select_queries(first_native + 1)
        tokens = native_query(first_native, "SELECT llm_generate_staged('granite', llm_chat('granite','ab'), 3, 2)")
        assert len(tokens.strip("[]").split(",")) == 3
        assert select_queries(first_native) - first_before == 5  # 3 stages, generator and counter
        assert select_queries(first_native + 1) - second_before == 4  # 3 stages and counter
    finally:
        succeeds("stop")


def test_demo_reports_cluster_and_baseline_rates(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    demo = scripts / "demo_granite.sh"
    shutil.copyfile(REPO / "scripts" / demo.name, demo)
    setup = scripts / "setup_cluster.sh"
    setup.write_text("#!/bin/sh\nexit 0\n")
    setup.chmod(0o755)
    cluster = tmp_path / "cluster"
    cluster.mkdir()
    (cluster / "cluster.tsv").write_text("granite\t2\t18133\t1\n")
    client = tmp_path / "clickhouse"
    client.write_text("""#!/bin/sh
case "$*" in
    *llm_generate_staged*) printf '[1,2,3,4]\\n'; printf '2.000\\n' >&2 ;;
    *llm_generate*) printf '[1,2,3,4]\\n'; printf '4.000\\n' >&2 ;;
    *llm_chat*) printf 'formatted prompt\\n' ;;
    *llm_detokenize*) printf 'Tokyo\\n' ;;
esac
""")
    client.chmod(0o755)

    result = subprocess.run(
        ["bash", str(demo)], check=True, capture_output=True, text=True,
        env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
             "CLUSTER_DIR": str(cluster), "RUNS": "2"},
    )
    assert "cluster, run 1: 4 generated tokens in 2.000 s (2.000 tokens/s)" in result.stdout
    assert "single, run 2: 4 generated tokens in 4.000 s (1.000 tokens/s)" in result.stdout
    assert "Granite: Tokyo" in result.stdout
    assert "Cluster / single-node throughput: 2.000×" in result.stdout
