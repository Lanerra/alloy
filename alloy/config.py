"""User-facing architecture settings shared by training and export."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

from .model import AlloyModel

ROOT = Path(__file__).resolve().parents[1]
PORTABLE = ROOT / "portable"
VOCAB = 32768
EOD = 4


@dataclass(frozen=True)
class Config:
    layout: str
    dim: int
    heads: int
    ff: int
    gconv_inner: int
    max_len: int
    rope_base: float
    mup_base_dim: int | None
    mup_base_layers: int
    tie_embeddings: bool = False
    v1_resid: bool = False

    def __post_init__(self):
        if not isinstance(self.layout, str) or not self.layout or set(self.layout) - set("CRSA"):
            raise ValueError("layout must be a nonempty sequence of C, R, S and A")
        for key, value in asdict(self).items():
            if key in ("tie_embeddings", "v1_resid"):
                if type(value) is not bool:
                    raise TypeError(f"{key} must be boolean")
                continue
            if key == "mup_base_dim" and value is None:
                continue
            if key not in ("layout", "rope_base") and (type(value) is not int or value < 1):
                raise ValueError(f"{key} must be a positive integer")
        if "S" in self.layout and self.max_len % 32:
            raise ValueError("sliding attention requires max_len divisible by 32")
        if self.v1_resid:
            source = self.layout.find("S") if "S" in self.layout else self.layout.find("A")
            if source < 0 or "A" not in self.layout[source + 1:]:
                raise ValueError("v1_resid needs a source attention layer and later full attention")
        if self.dim % (2 * self.heads) or self.dim // self.heads > 128:
            raise ValueError("dim / heads must be an even integer in [2, 128]")
        if not math.isfinite(self.rope_base) or self.rope_base <= 1:
            raise ValueError("rope_base must be finite and greater than one")

    @classmethod
    def read(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def indices(self, kind):
        return tuple(i for i, op in enumerate(self.layout) if op == kind)

    def build(self, seed=2801):
        torch.manual_seed(seed)
        return AlloyModel(
            dim=self.dim,
            heads=self.heads,
            layers=len(self.layout),
            ff=self.ff,
            vocab=VOCAB,
            max_len=self.max_len,
            rope_base=self.rope_base,
            gconv_inner=self.gconv_inner,
            gconv_kernel=4,
            ffn_type="swiglu",
            field_indices=self.indices("R"),
            attention_indices=self.indices("A"),
            swa_indices=self.indices("S"),
            swa_window=32,
            v1_resid=self.v1_resid,
            field_key_act="linear_sphere",
            use_e1_fix=True,
            qk_rmsnorm=True,
            attn_qkv_conv=True,
            embed_norm=True,
            x0_resid=True,
            peri_ln=True,
            tie_embeddings=self.tie_embeddings,
            mup_base_dim=self.mup_base_dim,
            mup_base_layers=self.mup_base_layers,
            seed=seed,
        )

    def hf_config(self):
        config = json.loads((PORTABLE / "config.json").read_text())
        config.update(
            hidden_size=self.dim,
            num_hidden_layers=len(self.layout),
            num_attention_heads=self.heads,
            intermediate_size=self.ff,
            conv_size=self.gconv_inner,
            max_position_embeddings=self.max_len,
            rope_theta=self.rope_base,
            field_layers=list(self.indices("R")),
            attention_layers=list(self.indices("A")),
            tie_word_embeddings=self.tie_embeddings,
        )
        if "S" in self.layout:
            config["swa_layers"] = list(self.indices("S"))
        if self.v1_resid:
            config["v1_resid"] = True
        return config


def load_weights(model, path):
    """Restore the shared output projection if safetensors stored it only once."""
    weights = load_file(path)
    if model.tie_embeddings:
        embedding = weights["embedding.weight"]
        if "lm_head.weight" in weights and not torch.equal(weights["lm_head.weight"], embedding):
            raise ValueError("separate input and output weights cannot be loaded as tied weights")
        weights["lm_head.weight"] = embedding
    model.load_state_dict(weights, strict=True)
