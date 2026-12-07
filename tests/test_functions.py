"""queryLLM, the llm_ UDFs and the HTTP API, set up from sql/ and config/ as the README does, on a
tiny model. A stand-in llama-server knows the synthetic vocabulary ("t0", "t1", ...): text "t1 t4"
<-> ids [1, 4]. The tiny model is installed under the name "granite" so the static config applies."""

import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from conftest import REPO, make_db
from reference import Model
from clickhouse_granite.load import run_clickhouse
from clickhouse_granite.reader import GGUFModel
from clickhouse_granite.sql import functions_sql

pytestmark = pytest.mark.skipif(shutil.which("clickhouse") is None, reason="clickhouse not installed")


class FakeLlama(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template":
            out = {"prompt": body["messages"][-1]["content"]}  # no template: the text itself
        elif self.path == "/tokenize":
            out = {"tokens": [int(w[1:]) for w in body["content"].split()]}
        elif self.path == "/detokenize":
            out = {"content": " ".join(f"t{i}" for i in body["tokens"])}
        else:
            self.send_error(404)
            return
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_llama():
    srv = HTTPServer(("127.0.0.1", 0), FakeLlama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture
def installed(tiny_moe, tmp_path, fake_llama):
    """tmp_path/config: the repository's config/ pointed at the stand-in llama-server;
    tmp_path/data/granite: the database, with llm_generate and queryLLM made for the tiny model."""
    path, _ = tiny_moe
    config = tmp_path / "config"
    shutil.copytree(REPO / "config", config)
    xml = config / "llm_functions.xml"
    xml.write_text(xml.read_text().replace("http://127.0.0.1:18731", fake_llama))
    db = make_db(path, tmp_path / "data" / "granite")
    run_clickhouse(db, functions_sql(path, "granite", n_new=3, max_tokens=3))
    return tmp_path, Model(GGUFModel(path))


def query(root, sql):
    """clickhouse-local on the database with the UDFs, as in the README."""
    import subprocess

    res = subprocess.run(
        ["clickhouse", "local", "--path", "data/granite", "--query", sql, "--",
         "--user_defined_executable_functions_config=config/llm_functions.xml", "--user_scripts_path=config/"],
        cwd=root, capture_output=True, text=True,
    )
    if res.returncode:
        raise RuntimeError(res.stderr)
    return res.stdout


def test_components(installed):
    root, _ = installed
    out = query(root, "SELECT llm_chat('granite', 't1 t4'), llm_tokenize('granite', 't1 t4'), llm_detokenize('granite', [2, 9]) FORMAT TSV")
    assert out.strip().split("\t") == ["t1 t4", "[1,4]", "t2 t9"]


def test_query_llm_matches_numpy(installed):
    root, m = installed
    seq = [1, 4, 2, 9]
    for _ in range(3):
        seq.append(int(m.forward(seq)[-1].argmax()))
    want = " ".join(f"t{i}" for i in seq[4:])
    assert query(root, "SELECT queryLLM('granite', 't1 t4 t2 t9') FORMAT TSVRaw").strip() == want


def test_query_llm_other_model_is_an_error(installed):
    root, _ = installed
    with pytest.raises(RuntimeError, match="installed for model granite"):
        query(root, "SELECT queryLLM('other', 't1')")


def _post(url: str, body: dict) -> tuple[int, str, str]:
    import urllib.error
    import urllib.request

    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.headers["Content-Type"], r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.headers["Content-Type"], e.read().decode()


@pytest.fixture
def api(installed):
    """clickhouse server started with config/config.xml, as in the README, on free ports."""
    import socket
    import subprocess
    import time
    import urllib.request

    def free_port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    root, m = installed
    port = free_port()
    proc = subprocess.Popen(
        ["clickhouse", "server", "--config-file=config/config.xml", "--", f"--http_port={port}", f"--tcp_port={free_port()}"],
        cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(300):
        try:
            urllib.request.urlopen(url + "/ping", timeout=1)
            break
        except OSError:
            time.sleep(0.1)
    yield url, m
    proc.terminate()
    proc.wait(timeout=30)


def test_chat_completions(api):
    """POST /v1/chat/completions: the request body goes into one SELECT, the answer is the
    numpy greedy generation, in the shape of an OpenAI chat.completion."""
    import urllib.request

    url, m = api
    seq = [1, 4, 2, 9]
    for _ in range(3):
        seq.append(int(m.forward(seq)[-1].argmax()))
    body = {"model": "granite", "messages": [{"role": "user", "content": "t1 t4 t2 t9"}]}

    status, ctype, text = _post(url + "/v1/chat/completions", {**body, "max_tokens": 3})
    assert status == 200 and ctype.startswith("application/json"), text
    out = json.loads(text)
    assert out["object"] == "chat.completion" and out["model"] == "granite" and out["id"].startswith("chatcmpl-")
    choice = out["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": " ".join(f"t{i}" for i in seq[4:])}
    assert choice["finish_reason"] == "length"  # stopped at max_tokens
    assert out["usage"] == {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}

    # max_tokens is read from the request
    out = json.loads(_post(url + "/v1/chat/completions", {**body, "max_tokens": 1})[2])
    assert out["choices"][0]["message"]["content"] == f"t{seq[4]}"
    assert out["usage"]["completion_tokens"] == 1

    # the other routes
    with urllib.request.urlopen(url + "/v1/models") as r:
        assert json.load(r)["data"][0]["id"] == "granite"
    with urllib.request.urlopen(url + "/?query=SELECT%201") as r:  # ClickHouse's own HTTP API still works
        assert r.read().strip() == b"1"


def test_chat_completions_errors(api):
    url, _ = api
    body = {"model": "granite", "messages": [{"role": "user", "content": "t1"}]}
    status, _, text = _post(url + "/v1/chat/completions", {**body, "model": "other"})
    assert status != 200 and "installed for model granite" in text
    status, _, text = _post(url + "/v1/chat/completions", {**body, "stream": True})
    assert status != 200 and "stream is not supported" in text
