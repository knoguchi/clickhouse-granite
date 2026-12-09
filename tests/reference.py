"""Granite MoE / Qwen3 / Qwen3 MoE forward pass in numpy, read straight from a GGUF file. The tests compare the SQL
generation against it."""

from __future__ import annotations

import numpy as np

from clickhouse_granite.reader import Config, GGUFModel


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def rope(x: np.ndarray, base: float, neox: bool = False) -> np.ndarray:
    """x: (n_head, T, head_dim) at positions 0..T-1. Pair m is rotated by pos * base^(-2m / head_dim).
    The pairs are adjacent elements (2m, 2m+1), as llama.cpp does for Granite, or with ``neox`` the
    two halves of the head (m, m + head_dim/2), as for Qwen3."""
    _, T, d = x.shape
    inv = base ** (-np.arange(d // 2, dtype=np.float64) * 2 / d)
    ang = np.arange(T, dtype=np.float64)[:, None] * inv[None, :]
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    a, b = (slice(0, d // 2), slice(d // 2, d)) if neox else (slice(0, d, 2), slice(1, d, 2))
    x1, x2 = x[..., a], x[..., b]
    out = np.empty_like(x)
    out[..., a] = x1 * cos - x2 * sin
    out[..., b] = x2 * cos + x1 * sin
    return out


def route(logits: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k experts per token and their weights (softmax over the selected logits)."""
    idx = np.argsort(-logits, axis=-1)[:, :k]
    sel = np.take_along_axis(logits, idx, axis=-1).astype(np.float64)
    w = np.exp(sel - sel.max(axis=-1, keepdims=True))
    return idx, w / w.sum(axis=-1, keepdims=True)


class Model:
    def __init__(self, gguf: GGUFModel):
        self.gguf = gguf
        self.cfg = Config.from_gguf(gguf)
        self._cache: dict[str, np.ndarray] = {}

    def w(self, name: str) -> np.ndarray:
        if name not in self._cache:
            self._cache[name] = self.gguf.dequantized(name)
        return self._cache[name]

    def moe(self, layer: int, h: np.ndarray) -> np.ndarray:
        """Route each token to its top-k experts and mix their outputs (a dense FFN: just apply it)."""
        p = f"blk.{layer}."
        if not self.cfg.n_expert:
            G, U, D = (self.w(p + f"ffn_{n}.weight") for n in ("gate", "up", "down"))
            return (silu(h @ G.T) * (h @ U.T)) @ D.T
        idx, wts = route(h @ self.w(p + "ffn_gate_inp.weight").T, self.cfg.n_expert_used)
        G, U, D = (self.w(p + f"ffn_{n}_exps.weight") for n in ("gate", "up", "down"))
        out = np.zeros_like(h, dtype=np.float32)
        for e in np.unique(idx):
            rows, slot = np.nonzero(idx == e)
            x = h[rows]
            y = (silu(x @ G[e].T) * (x @ U[e].T)) @ D[e].T
            out[rows] += (wts[rows, slot][:, None] * y).astype(np.float32)
        return out

    def attention(self, layer: int, h: np.ndarray) -> np.ndarray:
        c, p = self.cfg, f"blk.{layer}."
        T = h.shape[0]
        q = (h @ self.w(p + "attn_q.weight").T).reshape(T, c.n_head, c.head_dim).transpose(1, 0, 2)
        k = (h @ self.w(p + "attn_k.weight").T).reshape(T, c.n_head_kv, c.head_dim).transpose(1, 0, 2)
        v = (h @ self.w(p + "attn_v.weight").T).reshape(T, c.n_head_kv, c.head_dim).transpose(1, 0, 2)
        if c.qk_norm:
            q = rms_norm(q, self.w(p + "attn_q_norm.weight"), c.rms_eps)
            k = rms_norm(k, self.w(p + "attn_k_norm.weight"), c.rms_eps)
        q, k = rope(q, c.rope_base, c.rope_neox), rope(k, c.rope_base, c.rope_neox)
        rep = c.n_head // c.n_head_kv
        k, v = np.repeat(k, rep, axis=0), np.repeat(v, rep, axis=0)
        scores = (q @ k.transpose(0, 2, 1)) * c.attn_scale
        scores = scores + np.triu(np.full((T, T), -np.inf, dtype=np.float32), 1)
        scores = scores - scores.max(axis=-1, keepdims=True)
        att = np.exp(scores)
        att /= att.sum(axis=-1, keepdims=True)
        out = (att @ v).transpose(1, 0, 2).reshape(T, c.n_head * c.head_dim)
        return out @ self.w(p + "attn_output.weight").T

    def forward(self, token_ids: list[int]) -> np.ndarray:
        """Logits (T, n_vocab) for every position."""
        c = self.cfg
        x = self.w("token_embd.weight")[np.asarray(token_ids)].astype(np.float32) * c.embedding_scale
        for layer in range(c.n_layer):
            p = f"blk.{layer}."
            x = x + c.residual_scale * self.attention(layer, rms_norm(x, self.w(p + "attn_norm.weight"), c.rms_eps))
            h = rms_norm(x, self.w(p + "ffn_norm.weight"), c.rms_eps)
            x = x + c.residual_scale * self.moe(layer, h)
        x = rms_norm(x, self.w("output_norm.weight"), c.rms_eps)
        out = self.w("output.weight") if self.gguf.has_tensor("output.weight") else self.w("token_embd.weight")
        return (x @ out.T) / c.logit_scale
