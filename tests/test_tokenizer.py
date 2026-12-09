"""llm_tokenize, llm_detokenize, llm_chat and llm_apply_template: SQL functions only.

On the tiny tokenizers they are compared with the plain-Python reference (tiny_tokenizer.py); on the
real Granite and Qwen3 vocabularies with token ids that llama.cpp's llama-server produced
(tests/data/tokenizer.json, 60 texts: Japanese, emoji, \\r\\n, tabs, digits, special tokens, ...)."""

import json
import shutil

import pytest

import tiny_tokenizer as tt
from conftest import GRANITE_GGUF, QWEN3_GGUF, REPO, make_tokenizer_db, needs_granite, needs_qwen3, write_moe_gguf, write_qwen_gguf
from clickhouse_granite.load import run_clickhouse
from clickhouse_granite.tokenizer import lit

pytestmark = pytest.mark.skipif(shutil.which("clickhouse") is None, reason="clickhouse not installed")

TEXTS = [
    "the abc ab 12  thee",
    "  ab   ab\n\n  the\tab  ",
    "it's THE 'll 're x123y  9",
    "a\r\n\r\n   b  \n c",
    "<|im_start|>ab<|im_end|>\n<|end_of_text|> the",
    "",
]


def tokenize_all(db, model, texts):
    """llm_tokenize of every text, in one clickhouse-local run."""
    sql = "".join(f"SELECT llm_tokenize({lit(model)}, {lit(t)}) AS t FORMAT JSONEachRow;\n" for t in texts)
    return [json.loads(line)["t"] for line in run_clickhouse(db, sql).splitlines()]


def detokenize_all(db, model, tokens):
    sql = "".join(f"SELECT llm_detokenize({lit(model)}, CAST({t} AS Array(UInt32))) AS t FORMAT JSONEachRow;\n" for t in tokens)
    return [json.loads(line)["t"] for line in run_clickhouse(db, sql).splitlines()]


@pytest.fixture(params=["granite", "qwen3"])
def tiny(request, tmp_path):
    kind = request.param
    gguf = tmp_path / "tiny.gguf"
    write_moe_gguf(gguf) if kind == "granite" else write_qwen_gguf(gguf, moe=False)
    return kind, make_tokenizer_db(gguf, tmp_path / "db", "m")


def test_tiny_tokenize(tiny):
    kind, db = tiny
    assert tokenize_all(db, "m", TEXTS) == [tt.tokenize(kind, t) for t in TEXTS]


def test_tiny_detokenize(tiny):
    kind, db = tiny
    tokens = [tt.tokenize(kind, t) for t in TEXTS]
    assert detokenize_all(db, "m", tokens) == TEXTS


def test_tiny_chat(tiny):
    kind, db = tiny
    out = run_clickhouse(db, f"SELECT llm_chat('m', {lit(TEXTS[0])}) AS t FORMAT JSONEachRow")
    assert json.loads(out)["t"] == tt.chat(kind, TEXTS[0])
    msgs = json.dumps([{"role": "user", "content": TEXTS[0]}])
    out = run_clickhouse(db, f"SELECT llm_apply_template('m', {lit(msgs)}) AS t FORMAT JSONEachRow")
    assert json.loads(out)["t"] == tt.chat(kind, TEXTS[0])


def test_other_model_is_an_error(tiny):
    _, db = tiny
    for sql in ("llm_tokenize('x', 'a')", "llm_detokenize('x', [1])", "llm_chat('x', 'a')", "llm_apply_template('x', '[]')"):
        with pytest.raises(RuntimeError, match="installed for model m"):
            run_clickhouse(db, f"SELECT {sql}")


GOLDEN = json.loads((REPO / "tests" / "data" / "tokenizer.json").read_text())


@pytest.mark.parametrize(
    "model, gguf", [pytest.param("granite", GRANITE_GGUF, marks=needs_granite), pytest.param("qwen3", QWEN3_GGUF, marks=needs_qwen3)]
)
def test_matches_llama_cpp(model, gguf, tmp_path):
    db = make_tokenizer_db(gguf, tmp_path / "db", model)
    texts, want = GOLDEN["texts"], GOLDEN[model]
    got = tokenize_all(db, model, texts)
    assert [i for i, (g, w) in enumerate(zip(got, want)) if g != w] == []
    assert detokenize_all(db, model, want) == texts
