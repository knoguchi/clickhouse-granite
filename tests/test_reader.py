import numpy as np
import pytest
from gguf import GGMLQuantizationType
from gguf.quants import dequantize, quantize

from conftest import TOKENS, TYPES
from clickhouse_granite.reader import GGUFModel, parse_tensor_name


@pytest.mark.parametrize(
    "name, expected",
    [
        ("blk.20.ffn_down.weight", (20, "ffn_down")),
        ("blk.3.attn_q.bias", (3, "attn_q.bias")),
        ("blk.1.ffn_gate_exps.weight", (1, "ffn_gate_exps")),
        ("token_embd.weight", (-1, "token_embd")),
        ("output_norm.weight", (-1, "output_norm")),
    ],
)
def test_parse_tensor_name(name, expected):
    assert parse_tensor_name(name) == expected


def test_shapes_are_numpy_order(tiny_gguf):
    path, arrays = tiny_gguf
    infos = {i.name: i for i in GGUFModel(path).tensor_infos()}
    for name, arr in arrays.items():
        assert infos[name].shape == arr.shape, name
        assert infos[name].n_elements == arr.size


def test_dequantize_matches_reference(tiny_gguf):
    path, arrays = tiny_gguf
    m = GGUFModel(path)
    for name, arr in arrays.items():
        got = m.dequantized(name)
        qtype = TYPES[name]
        if qtype == GGMLQuantizationType.F32:
            np.testing.assert_array_equal(got, arr)
        elif qtype == GGMLQuantizationType.F16:
            np.testing.assert_array_equal(got, arr.astype(np.float16).astype(np.float32))
        else:
            ref = dequantize(quantize(arr, qtype), qtype).reshape(arr.shape)
            np.testing.assert_array_equal(got, ref)
            np.testing.assert_allclose(got, arr, atol=0.05)  # Q8_0 is close to the original


def test_vocab(tiny_gguf):
    path, _ = tiny_gguf
    m = GGUFModel(path)
    assert m.field_value("general.architecture") == "llama"
    assert m.tokens() == TOKENS
