"""Build tiny synthetic GGUF files so tests need no downloaded model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gguf import GGMLQuantizationType, GGUFWriter
from gguf.quants import quantize

HIDDEN = 8
N_FF = 32  # Q8_0 needs the last axis to be a multiple of 32
N_EXPERT = 2
TOKENS = ["<s>", "</s>", "a", "b", "c", "Ġking", "Ġman", "Ġwoman", "Ġqueen", "東京", "x", "y"]


def _arrays(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    f = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    return {
        "token_embd.weight": f(len(TOKENS), HIDDEN),
        "blk.0.attn_norm.weight": f(HIDDEN),
        "blk.0.attn_q.weight": f(HIDDEN, HIDDEN),
        "blk.0.ffn_gate.weight": f(N_FF, HIDDEN),
        "blk.0.ffn_up.weight": f(N_FF, HIDDEN),
        "blk.0.ffn_down.weight": f(HIDDEN, N_FF),
        "blk.1.ffn_gate_exps.weight": f(N_EXPERT, N_FF, HIDDEN),
        "blk.1.ffn_down_exps.weight": f(N_EXPERT, HIDDEN, N_FF),
        "output.weight": f(len(TOKENS), HIDDEN),
    }


# tensor name -> storage type
TYPES = {
    "token_embd.weight": GGMLQuantizationType.F32,
    "blk.0.attn_norm.weight": GGMLQuantizationType.F32,
    "blk.0.attn_q.weight": GGMLQuantizationType.F16,
    "blk.0.ffn_gate.weight": GGMLQuantizationType.F16,
    "blk.0.ffn_up.weight": GGMLQuantizationType.F32,
    "blk.0.ffn_down.weight": GGMLQuantizationType.Q8_0,
    "blk.1.ffn_gate_exps.weight": GGMLQuantizationType.F32,
    "blk.1.ffn_down_exps.weight": GGMLQuantizationType.Q8_0,
    "output.weight": GGMLQuantizationType.F32,
}


def write_gguf(path) -> dict[str, np.ndarray]:
    """A GGUF with tensors in several storage types, for the reader."""
    arrays = _arrays()
    w = GGUFWriter(str(path), "llama")
    w.add_block_count(2)
    w.add_token_list(TOKENS)
    w.add_token_types([1] * len(TOKENS))
    for name, arr in arrays.items():
        qtype = TYPES[name]
        if qtype == GGMLQuantizationType.F32:
            w.add_tensor(name, arr)
        elif qtype == GGMLQuantizationType.F16:
            w.add_tensor(name, arr.astype(np.float16))
        else:
            w.add_tensor(name, quantize(arr, qtype), raw_dtype=qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return arrays


@pytest.fixture
def tiny_gguf(tmp_path):
    path = tmp_path / "tiny.gguf"
    arrays = write_gguf(path)
    return path, arrays


REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- tiny granitemoe model
MOE = dict(n_embd=16, n_head=4, n_head_kv=2, n_ff=32, n_layer=2, n_expert=4, n_expert_used=2)
MOE_VOCAB = 10


def moe_arrays(seed: int = 1) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    f = lambda *s: (0.3 * rng.standard_normal(s)).astype(np.float32)  # noqa: E731
    D, F, E = MOE["n_embd"], MOE["n_ff"], MOE["n_expert"]
    kv = D // MOE["n_head"] * MOE["n_head_kv"]
    arrays = {"token_embd.weight": f(MOE_VOCAB, D), "output_norm.weight": 1 + f(D)}
    for i in range(MOE["n_layer"]):
        p = f"blk.{i}."
        arrays |= {
            p + "attn_norm.weight": 1 + f(D),
            p + "attn_q.weight": f(D, D),
            p + "attn_k.weight": f(kv, D),
            p + "attn_v.weight": f(kv, D),
            p + "attn_output.weight": f(D, D),
            p + "ffn_norm.weight": 1 + f(D),
            p + "ffn_gate_inp.weight": 3 * f(E, D),  # sharper routing
            p + "ffn_gate_exps.weight": f(E, F, D),
            p + "ffn_up_exps.weight": f(E, F, D),
            p + "ffn_down_exps.weight": f(E, D, F),
        }
    return arrays


def write_moe_gguf(path) -> dict[str, np.ndarray]:
    arrays = moe_arrays()
    w = GGUFWriter(str(path), "granitemoe")
    w.add_block_count(MOE["n_layer"])
    w.add_context_length(128)
    w.add_embedding_length(MOE["n_embd"])
    w.add_feed_forward_length(MOE["n_ff"])
    w.add_head_count(MOE["n_head"])
    w.add_head_count_kv(MOE["n_head_kv"])
    w.add_rope_freq_base(10000.0)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_expert_count(MOE["n_expert"])
    w.add_expert_used_count(MOE["n_expert_used"])
    w.add_attention_scale(0.2)
    w.add_embedding_scale(3.0)
    w.add_residual_scale(0.5)
    w.add_logit_scale(2.0)
    w.add_token_list([f"t{i}" for i in range(MOE_VOCAB)])
    for name, arr in arrays.items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return arrays


@pytest.fixture
def tiny_moe(tmp_path):
    path = tmp_path / "tiny_moe.gguf"
    arrays = write_moe_gguf(path)
    return path, arrays


GRANITE_GGUF = REPO / "models" / "granite-3.1-1b-a400m-instruct-Q8_0.gguf"
needs_granite = pytest.mark.skipif(not GRANITE_GGUF.exists(), reason=f"{GRANITE_GGUF.name} not downloaded")


# ---------------------------------------------------------------- databases


def make_db(gguf, path, model: str = "granite"):
    """A data directory set up as the README does: sql/schema.sql, then `clickhouse-granite load`."""
    from clickhouse_granite.load import load_gguf, run_clickhouse

    run_clickhouse(path, (REPO / "sql" / "schema.sql").read_text())
    load_gguf(gguf, path, model, log=lambda *a: None)
    return path
