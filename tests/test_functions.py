"""queryLLM, the llm_ functions and the HTTP API, set up from sql/ and config/ as the README does, on
a tiny model with a tiny byte-level BPE tokenizer (tiny_tokenizer.py). Every function is an SQL
function: nothing else runs. The tiny model is installed under the name "granite" so the static
config applies."""

import json
import shutil

import pytest

import tiny_tokenizer as tt
from conftest import REPO, make_db
from reference import Model
from clickhouse_granite.load import run_clickhouse
from clickhouse_granite.reader import GGUFModel
from clickhouse_granite.sql import functions_sql

pytestmark = pytest.mark.skipif(shutil.which("clickhouse") is None, reason="clickhouse not installed")

QUESTION = "the abc ab 12  thee"


@pytest.fixture
def installed(tiny_moe, tmp_path):
    """tmp_path/config: the repository's config/; tmp_path/data/granite: the database, with the
    functions made for the tiny model."""
    path, _ = tiny_moe
    shutil.copytree(REPO / "config", tmp_path / "config")
    db = make_db(path, tmp_path / "data" / "granite")
    run_clickhouse(db, functions_sql(path, "granite", n_new=3, max_tokens=3))
    return tmp_path, Model(GGUFModel(path))


def query(root, sql):
    """clickhouse-local on the database, as in the README."""
    import subprocess

    res = subprocess.run(
        ["clickhouse", "local", "--path", "data/granite", "--query", sql],
        cwd=root, capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    if res.returncode:
        raise RuntimeError(res.stderr)
    return res.stdout


def greedy(m, prompt: list[int], n: int) -> list[int]:
    """numpy greedy generation of up to n tokens, ending at a stop token (not returned)."""
    stop = m.cfg.stop_tokens(m.gguf)
    seq = list(prompt)
    for _ in range(n):
        seq.append(int(m.forward(seq)[-1].argmax()))
        if seq[-1] in stop:
            return seq[len(prompt) : -1]
    return seq[len(prompt) :]


def test_components(installed):
    root, _ = installed
    prompt = tt.chat("granite", QUESTION)
    ids = tt.tokenize("granite", prompt)
    out = query(root, f"SELECT llm_chat('granite', '{QUESTION}') AS t FORMAT JSONEachRow")
    assert json.loads(out)["t"] == prompt
    out = query(root, f"SELECT llm_tokenize('granite', llm_chat('granite', '{QUESTION}')) AS t FORMAT JSONEachRow")
    assert json.loads(out)["t"] == ids
    out = query(root, f"SELECT llm_detokenize('granite', {ids}) AS t FORMAT JSONEachRow")
    assert json.loads(out)["t"] == prompt


def test_query_llm_matches_numpy(installed):
    root, m = installed
    want = tt.detokenize("granite", greedy(m, tt.tokenize("granite", tt.chat("granite", QUESTION)), 3))
    assert query(root, f"SELECT queryLLM('granite', '{QUESTION}') FORMAT TSVRaw").rstrip("\n") == want


def test_query_llm_other_model_is_an_error(installed):
    root, _ = installed
    with pytest.raises(RuntimeError, match="installed for model granite"):
        query(root, "SELECT queryLLM('other', 't1')")
    with pytest.raises(RuntimeError, match="installed for model granite"):
        query(root, "SELECT llm_tokenize('other', 't1')")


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
    prompt = tt.tokenize("granite", tt.chat("granite", QUESTION))
    gen = greedy(m, prompt, 3)
    body = {"model": "granite", "messages": [{"role": "user", "content": QUESTION}]}

    status, ctype, text = _post(url + "/v1/chat/completions", {**body, "max_tokens": 3})
    assert status == 200 and ctype.startswith("application/json"), text
    out = json.loads(text)
    assert out["object"] == "chat.completion" and out["model"] == "granite" and out["id"].startswith("chatcmpl-")
    choice = out["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": tt.detokenize("granite", gen)}
    assert choice["finish_reason"] == ("length" if len(gen) == 3 else "stop")
    n = len(prompt)
    assert out["usage"] == {"prompt_tokens": n, "completion_tokens": len(gen), "total_tokens": n + len(gen)}

    # max_tokens is read from the request
    out = json.loads(_post(url + "/v1/chat/completions", {**body, "max_tokens": 1})[2])
    assert out["choices"][0]["message"]["content"] == tt.detokenize("granite", gen[:1])
    assert out["usage"]["completion_tokens"] == len(gen[:1])

    # the other routes
    with urllib.request.urlopen(url + "/v1/models") as r:
        assert json.load(r)["data"][0]["id"] == "granite"
    with urllib.request.urlopen(url + "/?query=SELECT%201") as r:  # ClickHouse's own HTTP API still works
        assert r.read().strip() == b"1"


def test_chat_completions_errors(api):
    url, _ = api
    body = {"model": "granite", "messages": [{"role": "user", "content": QUESTION}]}
    status, _, text = _post(url + "/v1/chat/completions", {**body, "model": "other"})
    assert status != 200 and "installed for model granite" in text
    status, _, text = _post(url + "/v1/chat/completions", {**body, "stream": True})
    assert status != 200 and "stream is not supported" in text
