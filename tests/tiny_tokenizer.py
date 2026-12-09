"""A tiny byte-level BPE tokenizer for the synthetic models, and a plain-Python reference of what
llama.cpp does with it, for ASCII text (\\p{L} is [A-Za-z], \\p{N} is [0-9]). The SQL tokenizer is
checked against it here, and against llama.cpp itself on the real models (test_tokenizer.py)."""

from __future__ import annotations

import re

from clickhouse_granite.tokenizer import byte_symbols

MERGES = [("a", "b"), ("Ġ", "a"), ("Ġa", "b"), ("t", "h"), ("Ġ", "th"), ("e", "e")]

# kind -> (special tokens, tokenizer.ggml.pre, a chat template the tokenizer recognises)
KINDS = {
    "granite": (["<|end_of_text|>", "<|start_of_role|>", "<|end_of_role|>"], "refact", "<|start_of_role|>"),
    "qwen3": (
        ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"],
        "qwen2",
        "<|im_start|> enable_thinking",
    ),
}


def vocab(kind: str) -> tuple[list[str], list[int]]:
    """Token texts and types: the special tokens (type 3) first, then a symbol per byte, then the merges."""
    special = KINDS[kind][0]
    texts = special + byte_symbols() + [a + b for a, b in MERGES]
    return texts, [3] * len(special) + [1] * (len(texts) - len(special))


def add_tokenizer(w, kind: str) -> int:
    """Write the tokenizer of ``kind`` into the GGUFWriter ``w``; returns the vocabulary size."""
    texts, types = vocab(kind)
    special, pre, template = KINDS[kind]
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(pre)
    w.add_token_list(texts)
    w.add_token_types(types)
    w.add_token_merges([f"{a} {b}" for a, b in MERGES])
    w.add_eos_token_id(0)
    w.add_chat_template(template)
    return len(texts)


_PRE = {
    "qwen2": r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]"
    r"| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "refact": r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+",
}


def tokenize(kind: str, text: str) -> list[int]:
    texts, _ = vocab(kind)
    special, pre, _ = KINDS[kind]
    ids = {t: i for i, t in enumerate(texts)}
    rank = {m: r for r, m in enumerate(MERGES)}
    sym = byte_symbols()
    out = []
    for part in re.split("(" + "|".join(map(re.escape, special)) + ")", text):
        if part in special:
            out.append(ids[part])
            continue
        # Granite splits off every digit first
        pieces = re.split("([0-9])", part) if pre == "refact" else [part]
        for piece in pieces:
            for word in re.findall(_PRE[pre], piece):
                s = [sym[b] for b in word.encode()]
                while len(s) > 1:
                    best = min(range(len(s) - 1), key=lambda k: (rank.get((s[k], s[k + 1]), 1 << 30), k))
                    if (s[best], s[best + 1]) not in rank:
                        break
                    s[best : best + 2] = [s[best] + s[best + 1]]
                out += [ids[x] for x in s]
    return out


def detokenize(kind: str, tokens: list[int]) -> str:
    texts, types = vocab(kind)
    back = {c: b for b, c in enumerate(byte_symbols())}
    out = b""
    for t in tokens:
        out += texts[t].encode() if types[t] == 3 else bytes(back[c] for c in texts[t])
    return out.decode("utf-8", errors="replace")


def chat(kind: str, question: str) -> str:
    """The chat template with one user message."""
    if kind == "granite":
        system = "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant."
        return (
            f"<|start_of_role|>system<|end_of_role|>{system}<|end_of_text|> "
            f"<|start_of_role|>user<|end_of_role|>{question}<|end_of_text|> <|start_of_role|>assistant<|end_of_role|>"
        )
    return f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
