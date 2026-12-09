"""The numpy reference itself: hyperparameters, causality, and the pieces it is built from."""

import numpy as np
import pytest

from conftest import MOE, MOE_VOCAB, QWEN
from reference import Model, rms_norm, rope, route
from clickhouse_granite.reader import Config, GGUFModel

IDS = [0, 1, 4, 5, 6, 3, 2, 7, 0, 4]


@pytest.fixture
def model(tiny_moe):
    path, _ = tiny_moe
    return Model(GGUFModel(path))


def test_config_from_gguf(model):
    c = model.cfg
    assert (c.n_layer, c.n_embd, c.n_ff, c.n_head, c.n_head_kv, c.n_expert, c.n_expert_used) == (
        MOE["n_layer"], MOE["n_embd"], MOE["n_ff"], MOE["n_head"], MOE["n_head_kv"], MOE["n_expert"], MOE["n_expert_used"],
    )
    assert (c.attn_scale, c.embedding_scale, c.residual_scale, c.logit_scale) == pytest.approx((0.2, 3.0, 0.5, 2.0))


def test_qwen_config(tiny_any):
    c = Config.from_gguf(GGUFModel(tiny_any))
    if c.arch == "granitemoe":
        assert (c.head_dim, c.qk_norm, c.rope_neox) == (MOE["n_embd"] // MOE["n_head"], False, False)
        return
    assert (c.head_dim, c.qk_norm, c.rope_neox) == (QWEN["head_dim"], True, True)
    assert c.attn_scale == pytest.approx(QWEN["head_dim"] ** -0.5)
    assert (c.embedding_scale, c.residual_scale, c.logit_scale) == (1.0, 1.0, 1.0)
    assert (c.n_expert, c.n_ff) == ((QWEN["n_expert"], QWEN["n_ff"]) if c.arch == "qwen3moe" else (0, QWEN["n_ff"]))


def test_causal_every_arch(tiny_any):
    m = Model(GGUFModel(tiny_any))
    full = m.forward(IDS)
    assert full.shape == (len(IDS), len(m.gguf.tokens())) and np.isfinite(full).all()
    for t in (1, 5):
        np.testing.assert_allclose(m.forward(IDS[:t]), full[:t], rtol=1e-5, atol=1e-5)


def test_unsupported_architecture(tiny_gguf):
    path, _ = tiny_gguf  # architecture "llama"
    with pytest.raises(NotImplementedError):
        Config.from_gguf(GGUFModel(path))


def test_logits_shape_and_finite(model):
    logits = model.forward(IDS)
    assert logits.shape == (len(IDS), MOE_VOCAB)
    assert np.isfinite(logits).all()


def test_causal(model):
    """Position t must not see tokens after t."""
    full = model.forward(IDS)
    for t in (1, 5, len(IDS) - 1):
        np.testing.assert_allclose(model.forward(IDS[:t]), full[:t], rtol=1e-5, atol=1e-5)


def test_route():
    idx, w = route(np.array([[0.0, 3.0, 1.0, 2.0]]), 2)
    assert idx.tolist() == [[1, 3]]
    np.testing.assert_allclose(w, [[np.e / (np.e + 1), 1 / (np.e + 1)]])


def test_rms_norm():
    x = np.array([[3.0, 4.0]], dtype=np.float32)
    np.testing.assert_allclose(rms_norm(x, np.ones(2, np.float32), 0.0), x / np.sqrt(12.5), rtol=1e-6)


def test_rope_properties():
    rng = np.random.default_rng(3)
    q = rng.standard_normal((2, 6, 8)).astype(np.float32)
    k = rng.standard_normal((2, 6, 8)).astype(np.float32)
    for neox in (False, True):
        _check_rope(q, k, neox)


def _check_rope(q, k, neox):
    rq = rope(q, 10000.0, neox)
    # position 0 is not rotated, and rotation keeps vector lengths
    np.testing.assert_allclose(rq[:, 0], q[:, 0], rtol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(rq, axis=-1), np.linalg.norm(q, axis=-1), rtol=1e-5)
    # q·k depends only on the distance between positions: same vectors at (1,3) and (2,4)
    rq, rk = rope(np.repeat(q[:, :1], 6, axis=1), 10000.0, neox), rope(np.repeat(k[:, :1], 6, axis=1), 10000.0, neox)
    a = np.einsum("hd,hd->h", rq[:, 3], rk[:, 1])
    b = np.einsum("hd,hd->h", rq[:, 4], rk[:, 2])
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)
