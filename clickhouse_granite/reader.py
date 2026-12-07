"""Read a GGUF file into plain Python/numpy structures.

Conventions:
- ggml dims (``ne``) are the reverse of numpy shape. We always work in numpy order.
- A "row" is one vector along the LAST numpy axis (= ggml ``ne0``).
- For ``*_exps`` (MoE) tensors the FIRST numpy axis is the expert index.
- Tensors outside ``blk.N.`` get ``layer = -1``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

_BLOCK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

@dataclass(frozen=True)
class TensorInfo:
    name: str          # full GGUF name, e.g. "blk.20.ffn_down.weight"
    layer: int         # -1 when not inside a block
    kind: str          # e.g. "ffn_down", "attn_q", "token_embd", "attn_q.bias"
    shape: tuple[int, ...]  # numpy order
    ggml_type: str
    n_elements: int


def parse_tensor_name(name: str) -> tuple[int, str]:
    """Return (layer, kind) for a GGUF tensor name.

    ``blk.20.ffn_down.weight`` -> (20, "ffn_down")
    ``blk.3.attn_q.bias``      -> (3, "attn_q.bias")
    ``token_embd.weight``      -> (-1, "token_embd")
    """
    layer = -1
    rest = name
    m = _BLOCK_RE.match(name)
    if m:
        layer = int(m.group(1))
        rest = m.group(2)
    if rest.endswith(".weight"):
        rest = rest[: -len(".weight")]
    return layer, rest


class GGUFModel:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.reader = GGUFReader(self.path)
        self._tensors = {t.name: t for t in self.reader.tensors}

    # ---------------------------------------------------------------- metadata
    def field_value(self, key: str) -> Any:
        field = self.reader.get_field(key)
        return None if field is None else field.contents()

    # ----------------------------------------------------------------- tensors
    def tensor_infos(self) -> list[TensorInfo]:
        infos = []
        for t in self.reader.tensors:
            layer, kind = parse_tensor_name(t.name)
            infos.append(
                TensorInfo(
                    name=t.name,
                    layer=layer,
                    kind=kind,
                    shape=tuple(int(d) for d in reversed(t.shape.tolist())),
                    ggml_type=t.tensor_type.name,
                    n_elements=int(t.n_elements),
                )
            )
        return infos

    def has_tensor(self, name: str) -> bool:
        return name in self._tensors

    def dequantized(self, name: str) -> np.ndarray:
        """Return the tensor as float32 in numpy order."""
        t = self._tensors[name]
        shape = tuple(int(d) for d in reversed(t.shape.tolist()))
        try:
            arr = dequantize(t.data, t.tensor_type)
        except NotImplementedError as e:
            raise NotImplementedError(f"{name}: cannot dequantize ggml type {t.tensor_type.name}") from e
        return np.ascontiguousarray(arr, dtype=np.float32).reshape(shape)

    # ------------------------------------------------------------------- vocab
    def tokens(self) -> list[str]:
        return self.field_value("tokenizer.ggml.tokens") or []

    def token_types(self) -> list[int]:
        return self.field_value("tokenizer.ggml.token_type") or []

@dataclass(frozen=True)
class Config:
    arch: str
    n_layer: int
    n_embd: int
    n_ff: int
    n_head: int
    n_head_kv: int
    rope_base: float
    rms_eps: float
    attn_scale: float
    embedding_scale: float
    residual_scale: float
    logit_scale: float               # logits are divided by this
    n_expert: int
    n_expert_used: int

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @classmethod
    def from_gguf(cls, m: GGUFModel) -> "Config":
        """Hyperparameters of a Granite MoE (``granitemoe``) GGUF file."""
        arch = m.field_value("general.architecture")
        if arch != "granitemoe":
            raise NotImplementedError(f"architecture {arch!r} is not supported, only granitemoe")
        g = lambda k, default=None: (  # noqa: E731
            v if (v := m.field_value(f"{arch}.{k}")) is not None else default
        )
        return cls(
            arch=arch,
            n_layer=int(g("block_count")),
            n_embd=int(g("embedding_length")),
            n_ff=int(g("feed_forward_length")),
            n_head=int(g("attention.head_count")),
            n_head_kv=int(g("attention.head_count_kv")),
            rope_base=float(g("rope.freq_base")),
            rms_eps=float(g("attention.layer_norm_rms_epsilon")),
            attn_scale=float(g("attention.scale")),
            embedding_scale=float(g("embedding_scale", 1.0)),
            residual_scale=float(g("residual_scale", 1.0)),
            logit_scale=float(g("logit_scale", 1.0)),
            n_expert=int(g("expert_count")),
            n_expert_used=int(g("expert_used_count")),
        )
