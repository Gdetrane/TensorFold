"""Fast PyTorch BF16 LoRA / full-adapter distiller for DFly2's `hidden_correction`.

Supports three modes on a single DGX Spark (128 GiB UMA), local GPU, or CPU while
keeping the 3-layer MoE backbone frozen:
  - `--mode align`: Fine-tune full `hidden_correction` (LoRA or full) on `r24-30L-asym`
    continuations with shifted CE + optional frozen-DFly2 teacher KL.
  - `--mode mlp-only`: Distill an MLP-only `hidden_correction` (dropping
    `attentive_correction` per AngelSpec Table 11, saving ~1.8 ms/round) to match
    frozen full DFly2 + `r24-30L-asym` targets.
  - `--mode parallel-1pass`: Distill a 1-pass parallel MLP-only `hidden_correction`
    where all 5 draft slots condition only on `anchor_ids` (zero serial steps).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from __init__ import (
        DEFAULT_FIXTURE_ROOT,
        DEFAULT_MODEL_DIR,
        DEFAULT_TARGET_DIR,
        HC_ATTN_ALL_KEYS,
        HC_ATTN_PREFIX,
        HC_MLP_WEIGHT_KEYS,
        HC_NORM_KEYS,
        HC_PREFIX,
        ensure_dfly2_path,
    )
    from collect_r24_traces import load_trace_dataset
else:
    from . import (
        DEFAULT_FIXTURE_ROOT,
        DEFAULT_MODEL_DIR,
        DEFAULT_TARGET_DIR,
        HC_ATTN_ALL_KEYS,
        HC_ATTN_PREFIX,
        HC_MLP_WEIGHT_KEYS,
        HC_NORM_KEYS,
        HC_PREFIX,
        ensure_dfly2_path,
    )
    from .collect_r24_traces import load_trace_dataset

ensure_dfly2_path()

EPS = 1e-20
MODES = ("align", "mlp-only", "parallel-1pass")
ADAPTERS = ("lora", "full")


def rms_norm(x: torch.Tensor, weight: torch.Tensor, *, mla: bool = False) -> torch.Tensor:
    """Exact DFly2 RMSNorm matching `dfly2_ref.norm` (DFlashRMSNorm vs DSV41RMSNorm)."""
    f = x.float()
    unit = f * torch.rsqrt(f.square().mean(dim=-1, keepdim=True) + EPS)
    if mla:
        return (unit * weight.float()).to(x.dtype)
    return unit.to(x.dtype) * weight.to(x.dtype)


def rope_cs(pos: torch.Tensor, rope_dim: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact YaRN RoPE cos/sin matching `dfly2_ref.rope_cs` (supports smaller rope_dim for tests)."""
    half = rope_dim // 2
    device = pos.device
    freq = 160000.0 ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim)

    def turns(beta: float) -> float:
        return rope_dim * math.log(65536.0 / (beta * 2.0 * math.pi)) / (2.0 * math.log(160000.0))

    lo, hi = math.floor(turns(32.0)), math.ceil(turns(1.0))
    denom = max(1, hi - lo)
    keep = 1.0 - ((torch.arange(half, device=device, dtype=torch.float32) - lo) / denom).clamp(0.0, 1.0)
    inv = (1.0 / (16.0 * freq)) * (1.0 - keep) + (1.0 / freq) * keep
    angles = pos.float().unsqueeze(-1) * inv
    return angles.cos(), angles.sin()


def rotate(
    x: torch.Tensor, cs: tuple[torch.Tensor, torch.Tensor], *, inverse: bool = False
) -> torch.Tensor:
    cos, sin = cs
    rope_dim = cos.shape[-1] * 2
    if cos.ndim < x.ndim:
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    if inverse:
        sin = -sin
    a, b = x[..., -rope_dim:].float().unflatten(-1, (rope_dim // 2, 2)).unbind(-1)
    tail = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)
    if rope_dim == x.shape[-1]:
        return tail.to(x.dtype)
    return torch.cat((x[..., :-rope_dim], tail.to(x.dtype)), dim=-1)


def context_keys_device(
    ring: torch.Tensor, plane: torch.Tensor, ids: torch.Tensor, anchor: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Device-aware exact equivalent of `dfly2_ref.context_keys`."""
    device = ring.device
    valid = (ids >= 0) & (ids < anchor[:, None])
    if valid.any() and ids[valid].max() >= plane.size(1):
        raise ValueError("visible sparse ID outside stored global plane")
    ix = torch.where(valid, ids, torch.zeros_like(ids))
    if plane.size(1):
        sparse = plane.gather(1, ix[..., None].expand(-1, -1, plane.size(-1)))
    else:
        sparse = plane.new_zeros((*ix.shape, plane.size(-1)))
    window_pos = anchor[:, None] - ring.size(1) + torch.arange(ring.size(1), device=device)
    return torch.cat((sparse, ring), dim=1), torch.cat((valid, window_pos >= 0), dim=1)


def hc_attention(
    q: torch.Tensor, keys: torch.Tensor, valid: torch.Tensor, sink: torch.Tensor
) -> torch.Tensor:
    """Context attention with one zero-valued sink per head (matching `dfly2_ref.attention`)."""
    gathered = keys[:, None].expand(-1, q.size(1), -1, -1).contiguous().float()
    scores = (q.float() @ gathered.transpose(-1, -2)) * (q.size(-1) ** -0.5)
    scores = scores.masked_fill(~valid[:, None, None, :], -torch.inf)
    sink_col = sink.float().view(1, 1, -1, 1).expand(*scores.shape[:-1], 1)
    probs = torch.cat((scores, sink_col), dim=-1).softmax(dim=-1)[..., :-1]
    return (probs @ gathered).to(q.dtype)


def hc_gated_block(
    q: torch.Tensor,
    keys: torch.Tensor,
    ctx_read: torch.Tensor,
    alive: torch.Tensor,
    rel: torch.Tensor,
    sink: torch.Tensor,
    gate_logits: torch.Tensor,
    gate_bias: torch.Tensor,
    first_slot: int = 0,
) -> torch.Tensor:
    """Causal gated block attention matching `dfly2_ref.gated_block`."""
    device = q.device
    slots = torch.arange(first_slot, first_slot + q.size(1), device=device)
    distance = slots[:, None] - torch.arange(keys.size(1), device=device)
    logits = torch.einsum("bshd,bnd->bhsn", q.float(), keys.float()) * (q.size(-1) ** -0.5)
    logits = logits + rel.float()[:, distance.clamp_min(0)]
    logits = logits.masked_fill(distance < 0, torch.finfo(logits.dtype).min)
    total = torch.logaddexp(logits.logsumexp(dim=-1, keepdim=True), sink.float().view(1, -1, 1, 1))
    read = torch.einsum("bhsn,bnd->bshd", (logits - total).exp(), keys.float())
    gate = (gate_logits.float() + gate_bias.float()[:, slots].T).tanh()
    ctx_term = torch.where(alive[:, None, None, None], ctx_read.float(), 0.0)
    return (ctx_term + gate[..., None] * read).to(q.dtype)


class LoRALinear(nn.Module):
    """Linear layer wrapping a frozen BF16 base weight with FP32 LoRA or FP32 full master weight."""

    def __init__(
        self,
        base_weight: torch.Tensor,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
        trainable: bool = True,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        out_features, in_features = base_weight.shape
        self.out_features = out_features
        self.in_features = in_features
        self.orig_dtype = base_weight.dtype
        self.compute_dtype = compute_dtype
        self.rank = int(rank) if trainable else 0
        self.alpha = float(alpha)
        self.scaling = (self.alpha / self.rank) if self.rank > 0 else 0.0
        self.trainable = bool(trainable)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if trainable and self.rank == 0:
            # Full fine-tune with FP32 master weights for stable AdamW updates.
            self.weight = nn.Parameter(base_weight.detach().float().clone())
            self.register_buffer("base_weight", None)
            self.lora_A = None
            self.lora_B = None
        else:
            self.weight = None
            self.register_buffer("base_weight", base_weight.detach().to(compute_dtype).clone())
            if trainable and self.rank > 0:
                self.lora_A = nn.Parameter(torch.empty((self.rank, in_features), dtype=torch.float32))
                self.lora_B = nn.Parameter(torch.zeros((out_features, self.rank), dtype=torch.float32))
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
            else:
                self.lora_A = None
                self.lora_B = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight is not None:
            return F.linear(x, self.weight.to(x.dtype))
        out = F.linear(x, self.base_weight.to(x.dtype))
        if self.lora_A is not None and self.lora_B is not None:
            dropped = self.dropout(x).float()
            delta = F.linear(F.linear(dropped, self.lora_A), self.lora_B) * self.scaling
            out = out + delta.to(out.dtype)
        return out

    @torch.no_grad()
    def merged_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        target_dtype = self.orig_dtype if dtype is None else dtype
        if self.weight is not None:
            return self.weight.detach().to(target_dtype)
        w = self.base_weight.detach().float()
        if self.lora_A is not None and self.lora_B is not None:
            w = w + (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
        return w.to(target_dtype)


class GroupedLoRALinear(nn.Module):
    """Grouped projection (`attention.wo_a.weight`, shape `[G*R, D_g]`) with optional per-group LoRA."""

    def __init__(
        self,
        base_weight: torch.Tensor,
        *,
        o_groups: int,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
        trainable: bool = True,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        total_out, in_dim = base_weight.shape
        if total_out % o_groups != 0:
            raise ValueError(f"wo_a rows {total_out} not divisible by o_groups {o_groups}")
        self.o_groups = o_groups
        self.out_per_group = total_out // o_groups
        self.in_dim = in_dim
        self.orig_dtype = base_weight.dtype
        self.compute_dtype = compute_dtype
        self.rank = int(rank) if trainable else 0
        self.alpha = float(alpha)
        self.scaling = (self.alpha / self.rank) if self.rank > 0 else 0.0
        self.trainable = bool(trainable)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        grouped = base_weight.detach().reshape(o_groups, self.out_per_group, in_dim)
        if trainable and self.rank == 0:
            self.weight = nn.Parameter(grouped.float().clone())
            self.register_buffer("base_weight", None)
            self.lora_A = None
            self.lora_B = None
        else:
            self.weight = None
            self.register_buffer("base_weight", grouped.to(compute_dtype).clone())
            if trainable and self.rank > 0:
                self.lora_A = nn.Parameter(
                    torch.empty((o_groups, self.rank, in_dim), dtype=torch.float32)
                )
                self.lora_B = nn.Parameter(
                    torch.zeros((o_groups, self.out_per_group, self.rank), dtype=torch.float32)
                )
                for g in range(o_groups):
                    nn.init.kaiming_uniform_(self.lora_A[g], a=math.sqrt(5.0))
            else:
                self.lora_A = None
                self.lora_B = None

    def forward(self, groups: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(groups.dtype) if self.weight is not None else self.base_weight.to(groups.dtype)
        out = torch.einsum("...gd,grd->...gr", groups, w)
        if self.lora_A is not None and self.lora_B is not None:
            dropped = self.dropout(groups).float()
            mid = torch.einsum("...gd,gkd->...gk", dropped, self.lora_A)
            delta = torch.einsum("...gk,grk->...gr", mid, self.lora_B) * self.scaling
            out = out + delta.to(out.dtype)
        return out.flatten(-2)

    @torch.no_grad()
    def merged_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        target_dtype = self.orig_dtype if dtype is None else dtype
        if self.weight is not None:
            return self.weight.detach().reshape(self.o_groups * self.out_per_group, self.in_dim).to(target_dtype)
        w = self.base_weight.detach().float()
        if self.lora_A is not None and self.lora_B is not None:
            w = w + torch.bmm(self.lora_B.detach().float(), self.lora_A.detach().float()) * self.scaling
        return w.reshape(self.o_groups * self.out_per_group, self.in_dim).to(target_dtype)


class HiddenCorrectionModule(nn.Module):
    """Exact differentiable DFly2 `hidden_correction` supporting `align`, `mlp-only`, and `parallel-1pass`."""

    def __init__(
        self,
        weights: Mapping[str, torch.Tensor],
        *,
        mode: str = "align",
        adapter: str = "lora",
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        train_norms: bool = True,
        mlp_residual_boost: bool = False,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")
        if adapter not in ADAPTERS:
            raise ValueError(f"Unknown adapter {adapter!r}; expected one of {ADAPTERS}")

        self.mode = mode
        self.adapter = adapter
        self.mlp_only = mode in ("mlp-only", "parallel-1pass")
        self.parallel_1pass = mode == "parallel-1pass"
        self.lora_rank = int(lora_rank) if adapter == "lora" else 0
        self.lora_alpha = float(lora_alpha)
        self.train_norms = bool(train_norms)
        self.use_residual_boost = bool(mlp_residual_boost)
        self.compute_dtype = compute_dtype

        p = HC_PREFIX
        a = HC_ATTN_PREFIX

        h_norm = weights[p + "hidden_norm.weight"].detach().clone()
        e_norm = weights[p + "embed_norm.weight"].detach().clone()
        self.hidden_size = int(h_norm.shape[0])
        self.orig_dtypes: dict[str, torch.dtype] = {}
        for k in (
            p + "hidden_norm.weight",
            p + "embed_norm.weight",
            p + "gate_proj.weight",
            p + "up_proj.weight",
            p + "down_proj.weight",
        ):
            self.orig_dtypes[k] = weights[k].dtype

        if train_norms:
            self.hidden_norm = nn.Parameter(h_norm.float())
            self.embed_norm = nn.Parameter(e_norm.float())
        else:
            self.register_buffer("hidden_norm", h_norm.to(compute_dtype))
            self.register_buffer("embed_norm", e_norm.to(compute_dtype))

        linear_kw = dict(
            rank=self.lora_rank,
            alpha=self.lora_alpha,
            dropout=lora_dropout,
            trainable=True,
            compute_dtype=compute_dtype,
        )
        self.gate_proj = LoRALinear(weights[p + "gate_proj.weight"], **linear_kw)
        self.up_proj = LoRALinear(weights[p + "up_proj.weight"], **linear_kw)
        self.down_proj = LoRALinear(weights[p + "down_proj.weight"], **linear_kw)

        if self.use_residual_boost:
            # Multiplicative per-channel boost initialized to 1.0; folds losslessly into down_proj.weight on export.
            self.residual_boost = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.float32))
        else:
            self.residual_boost = None

        if not self.mlp_only:
            for k in HC_ATTN_ALL_KEYS:
                self.orig_dtypes[k] = weights[k].dtype
            q_in_w = weights[a + "q_in.weight"]
            wq_b_w = weights[a + "wq_b.weight"]
            kv_in_w = weights[a + "kv_in.weight"]
            wo_a_w = weights[a + "wo_a.weight"]
            wo_b_w = weights[a + "wo_b.weight"]
            bg_w = weights[a + "block_gate.weight"]

            self.n_heads = int(bg_w.shape[0])
            self.head_dim = int(kv_in_w.shape[0])
            if wq_b_w.shape[0] != self.n_heads * self.head_dim:
                raise ValueError(
                    f"wq_b shape {tuple(wq_b_w.shape)} incompatible with heads={self.n_heads}, head_dim={self.head_dim}"
                )
            self.heads_per_group = int(wo_a_w.shape[1] // self.head_dim)
            if self.n_heads % self.heads_per_group != 0:
                raise ValueError(
                    f"n_heads={self.n_heads} not divisible by heads_per_group={self.heads_per_group}"
                )
            self.o_groups = self.n_heads // self.heads_per_group
            self.rope_dim = min(64, self.head_dim)

            self.q_in = LoRALinear(q_in_w, **linear_kw)
            self.wq_b = LoRALinear(wq_b_w, **linear_kw)
            self.kv_in = LoRALinear(kv_in_w, **linear_kw)
            self.wo_a = GroupedLoRALinear(wo_a_w, o_groups=self.o_groups, **linear_kw)
            self.wo_b = LoRALinear(wo_b_w, **linear_kw)
            self.block_gate = LoRALinear(bg_w, **linear_kw)

            q_norm_w = weights[a + "q_norm.weight"].detach().clone()
            kv_norm_w = weights[a + "kv_norm.weight"].detach().clone()
            if train_norms:
                self.q_norm = nn.Parameter(q_norm_w.float())
                self.kv_norm = nn.Parameter(kv_norm_w.float())
            else:
                self.register_buffer("q_norm", q_norm_w.to(compute_dtype))
                self.register_buffer("kv_norm", kv_norm_w.to(compute_dtype))

            for buf_name in ("attn_sink", "block_sink", "block_rel_bias", "block_gate_bias"):
                self.register_buffer(buf_name, weights[a + buf_name].detach().float().clone())
        else:
            self.n_heads = 0
            self.head_dim = 0
            self.heads_per_group = 0
            self.o_groups = 0
            self.rope_dim = 64

    def _mlp_delta(self, hn: torch.Tensor, prev_emb: torch.Tensor) -> torch.Tensor:
        en = rms_norm(prev_emb.to(hn.dtype), self.embed_norm, mla=False)
        inputs = torch.cat((hn, en), dim=-1)
        delta = self.down_proj(F.silu(self.gate_proj(inputs)) * self.up_proj(inputs))
        if self.residual_boost is not None:
            delta = (delta.float() * self.residual_boost).to(delta.dtype)
        return delta, inputs

    def forward_teacher_forced(
        self,
        h: torch.Tensor,
        prev_emb: torch.Tensor,
        *,
        cs: tuple[torch.Tensor, torch.Tensor] | None = None,
        ctx: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Vectorized single-pass forward returning corrected hidden states for slots 1..5 `[B, 5, D]`."""
        h_c = h.to(self.compute_dtype)
        if self.mlp_only:
            # No cross-slot attention: compute slots 1..5 directly (saves 17% compute).
            h_slots = h_c[:, 1:6]
            hn = rms_norm(h_slots, self.hidden_norm, mla=False)
            delta, _ = self._mlp_delta(hn, prev_emb[:, 1:6])
            return h_slots + delta

        if cs is None or ctx is None:
            raise ValueError("Full hidden_correction (`align` mode) requires `cs` and `ctx`")
        hn = rms_norm(h_c, self.hidden_norm, mla=False)
        delta, inputs = self._mlp_delta(hn, prev_emb)

        keys, valid = ctx
        keys = F.pad(keys.to(self.compute_dtype), (0, 0, 0, 6))
        valid = F.pad(valid, (0, 6), value=False)

        cache = rotate(rms_norm(self.kv_in(inputs), self.kv_norm, mla=True), cs)
        q = rotate(
            self.wq_b(rms_norm(self.q_in(inputs), self.q_norm, mla=True)).unflatten(
                -1, (self.n_heads, self.head_dim)
            ),
            cs,
        )
        ctx_read = hc_attention(q, keys, valid, self.attn_sink)
        read = hc_gated_block(
            q,
            cache,
            ctx_read,
            valid.any(dim=-1),
            self.block_rel_bias,
            self.block_sink,
            self.block_gate(inputs),
            self.block_gate_bias,
        )
        groups = rotate(read, cs, inverse=True).unflatten(-2, (self.o_groups, self.heads_per_group)).flatten(-2)
        attn_out = self.wo_b(self.wo_a(groups))
        corrected = h_c + (delta + attn_out)
        return corrected[:, 1:6]

    @torch.no_grad()
    def generate(
        self,
        h: torch.Tensor,
        anchor_ids: torch.Tensor,
        embed_weight: torch.Tensor,
        head_weight: torch.Tensor,
        *,
        cs: tuple[torch.Tensor, torch.Tensor] | None = None,
        ctx: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_logits: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Autoregressive (or 1-pass parallel) evaluation returning `draft_tokens`, `corrected`, and `logits`."""
        device = h.device
        h_c = h.to(self.compute_dtype)
        anchor_cpu = anchor_ids.to(embed_weight.device)

        if self.parallel_1pass:
            prev_ids = anchor_cpu[:, None].expand(-1, 6)
            prev_emb = embed_weight[prev_ids].to(device=device, dtype=self.compute_dtype)
            corrected = self.forward_teacher_forced(h_c, prev_emb)
            logits = F.linear(corrected.to(head_weight.dtype), head_weight)
            tokens = logits.argmax(dim=-1)
            out: dict[str, torch.Tensor] = {"draft_tokens": tokens, "corrected": corrected}
            if return_logits:
                out["logits"] = logits
            return out

        prev = anchor_cpu[:, None].expand(-1, 6).clone()
        preds: list[torch.Tensor] = []
        corr_list: list[torch.Tensor] = []
        logit_list: list[torch.Tensor] = []

        if self.mlp_only:
            hn_all = rms_norm(h_c, self.hidden_norm, mla=False)
            for slot in range(1, 6):
                emb_slot = embed_weight[prev[:, slot]].to(device=device, dtype=self.compute_dtype)
                delta, _ = self._mlp_delta(hn_all[:, slot], emb_slot)
                corr = h_c[:, slot] + delta
                score = F.linear(corr.to(head_weight.dtype), head_weight)
                tok = score.argmax(dim=-1)
                preds.append(tok)
                corr_list.append(corr)
                if return_logits:
                    logit_list.append(score)
                if slot < 5:
                    prev[:, slot + 1] = tok.to(embed_weight.device)
        else:
            for slot in range(1, 6):
                prev_emb = embed_weight[prev].to(device=device, dtype=self.compute_dtype)
                corr_all = self.forward_teacher_forced(h_c, prev_emb, cs=cs, ctx=ctx)
                corr = corr_all[:, slot - 1]
                score = F.linear(corr.to(head_weight.dtype), head_weight)
                tok = score.argmax(dim=-1)
                preds.append(tok)
                corr_list.append(corr)
                if return_logits:
                    logit_list.append(score)
                if slot < 5:
                    prev[:, slot + 1] = tok.to(embed_weight.device)

        out = {
            "draft_tokens": torch.stack(preds, dim=1),
            "corrected": torch.stack(corr_list, dim=1),
        }
        if return_logits:
            out["logits"] = torch.stack(logit_list, dim=1)
        return out

    @torch.no_grad()
    def merged_hf_weights(self) -> dict[str, torch.Tensor]:
        """Return merged HF tensors ready for `export_to_dfly2.py` (exact HF keys & dtypes)."""
        p = HC_PREFIX
        a = HC_ATTN_PREFIX
        down_w = self.down_proj.merged_weight(torch.float32)
        if self.residual_boost is not None:
            down_w = down_w * self.residual_boost.detach().float()[:, None]

        out: dict[str, torch.Tensor] = {
            p + "hidden_norm.weight": self.hidden_norm.detach().to(self.orig_dtypes[p + "hidden_norm.weight"]).cpu(),
            p + "embed_norm.weight": self.embed_norm.detach().to(self.orig_dtypes[p + "embed_norm.weight"]).cpu(),
            p + "gate_proj.weight": self.gate_proj.merged_weight(self.orig_dtypes[p + "gate_proj.weight"]).cpu(),
            p + "up_proj.weight": self.up_proj.merged_weight(self.orig_dtypes[p + "up_proj.weight"]).cpu(),
            p + "down_proj.weight": down_w.to(self.orig_dtypes[p + "down_proj.weight"]).cpu(),
        }
        if not self.mlp_only:
            for name in ("q_in", "wq_b", "kv_in", "wo_a", "wo_b", "block_gate"):
                key = a + name + ".weight"
                out[key] = getattr(self, name).merged_weight(self.orig_dtypes[key]).cpu()
            out[a + "q_norm.weight"] = self.q_norm.detach().to(self.orig_dtypes[a + "q_norm.weight"]).cpu()
            out[a + "kv_norm.weight"] = self.kv_norm.detach().to(self.orig_dtypes[a + "kv_norm.weight"]).cpu()
            for name in ("attn_sink", "block_sink", "block_rel_bias", "block_gate_bias"):
                key = a + name
                out[key] = getattr(self, name).detach().to(self.orig_dtypes[key]).cpu()
        return out

    @torch.no_grad()
    def compact_adapter_state(self) -> dict[str, Any]:
        """Return compact LoRA factors (+ norms/boost) for ultra-small checkpoint storage."""
        p = HC_PREFIX
        a = HC_ATTN_PREFIX
        lora_factors: dict[str, dict[str, Any]] = {}
        layer_map: list[tuple[str, nn.Module]] = [
            (p + "gate_proj.weight", self.gate_proj),
            (p + "up_proj.weight", self.up_proj),
            (p + "down_proj.weight", self.down_proj),
        ]
        if not self.mlp_only:
            for name in ("q_in", "wq_b", "kv_in", "wo_a", "wo_b", "block_gate"):
                layer_map.append((a + name + ".weight", getattr(self, name)))

        for key, mod in layer_map:
            if mod.lora_A is not None and mod.lora_B is not None:
                lora_factors[key] = {
                    "lora_A": mod.lora_A.detach().cpu(),
                    "lora_B": mod.lora_B.detach().cpu(),
                    "scaling": float(mod.scaling),
                    "grouped": isinstance(mod, GroupedLoRALinear),
                }

        norms: dict[str, torch.Tensor] = {
            p + "hidden_norm.weight": self.hidden_norm.detach().to(self.orig_dtypes[p + "hidden_norm.weight"]).cpu(),
            p + "embed_norm.weight": self.embed_norm.detach().to(self.orig_dtypes[p + "embed_norm.weight"]).cpu(),
        }
        if not self.mlp_only:
            norms[a + "q_norm.weight"] = self.q_norm.detach().to(self.orig_dtypes[a + "q_norm.weight"]).cpu()
            norms[a + "kv_norm.weight"] = self.kv_norm.detach().to(self.orig_dtypes[a + "kv_norm.weight"]).cpu()

        state: dict[str, Any] = {"lora": lora_factors, "norms": norms}
        if self.residual_boost is not None:
            state["residual_boost"] = self.residual_boost.detach().cpu()
        return state

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _synthesize_proxy_hidden(
    anchor_ids: torch.Tensor,
    embed_weight: torch.Tensor,
    final_norm_weight: torch.Tensor | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build deterministic proxy `final_norm` `[B, 6, D]` for token-only traces lacking hidden dumps."""
    base = embed_weight[anchor_ids.to(embed_weight.device)].float()  # [B, D]
    b, d = base.shape
    slots = torch.arange(6, dtype=torch.float32)
    freqs = torch.arange(d, dtype=torch.float32) / max(1, d)
    # Deterministic slot-conditioned perturbation so slots 1..5 are distinct even without backbone replay.
    phase = slots[None, :, None] * (0.25 + freqs[None, None, :])
    h = base[:, None, :] + 0.05 * torch.sin(phase)
    if final_norm_weight is not None:
        h = rms_norm(h.to(dtype), final_norm_weight.to(dtype), mla=False)
    else:
        h = h.to(dtype)
    return h


def _prepare_sample(
    sample: Mapping[str, Any],
    *,
    embed_weight: torch.Tensor,
    head_weight: torch.Tensor,
    teacher_module: HiddenCorrectionModule | None,
    final_norm_weight: torch.Tensor | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    need_ctx: bool,
    need_teacher_hidden: bool,
    kl_topk: int,
    need_kl: bool,
) -> dict[str, Any]:
    """Prepare one training/eval batch with optional precomputed teacher hidden states & top-K logits."""
    anchor_ids = sample["anchor_ids"].long()
    anchor_pos = sample["anchor_pos"].long()
    target_tokens = sample["target_tokens"].long()
    draft_tokens = sample.get("draft_tokens", target_tokens).long()
    b = int(anchor_ids.shape[0])

    if sample.get("has_hidden_state", "final_norm" in sample) and "final_norm" in sample:
        h = sample["final_norm"].to(device=device, dtype=compute_dtype)
    else:
        h = _synthesize_proxy_hidden(anchor_ids, embed_weight, final_norm_weight, compute_dtype).to(device)

    cs = None
    ctx = None
    if need_ctx or (teacher_module is not None and not teacher_module.mlp_only):
        rope_dim = teacher_module.rope_dim if teacher_module is not None else 64
        pos_grid = anchor_pos.to(device)[:, None] + torch.arange(6, device=device)
        cs = rope_cs(pos_grid, rope_dim=rope_dim)
        if "rings" in sample and "plane" in sample and "indices" in sample:
            ring_l2 = sample["rings"][2].to(device=device, dtype=compute_dtype)
            plane = sample["plane"].to(device=device, dtype=compute_dtype)
            idx_l2 = sample["indices"][2].to(device=device)
            ctx = context_keys_device(ring_l2, plane, idx_l2, anchor_pos.to(device))
        else:
            # Empty context for token-only traces in `align` mode.
            head_dim = teacher_module.head_dim if teacher_module is not None else 512
            ctx = (
                torch.zeros((b, 0, head_dim), device=device, dtype=compute_dtype),
                torch.zeros((b, 0), device=device, dtype=torch.bool),
            )

    prev_tf = torch.cat((anchor_ids[:, None], anchor_ids[:, None], target_tokens[:, :4]), dim=1)
    prev_p1 = anchor_ids[:, None].expand(-1, 6).clone()

    teacher_corr: torch.Tensor | None = None
    same_prefix = torch.equal(target_tokens, draft_tokens)
    if (
        same_prefix
        and "teacher_corr_out" in sample
        and sample["teacher_corr_out"] is not None
    ):
        teacher_corr = sample["teacher_corr_out"].to(device=device, dtype=compute_dtype)
    elif (need_teacher_hidden or need_kl) and teacher_module is not None:
        with torch.no_grad():
            prev_emb = embed_weight[prev_tf.to(embed_weight.device)].to(device=device, dtype=compute_dtype)
            teacher_corr = teacher_module.forward_teacher_forced(h, prev_emb, cs=cs, ctx=ctx).detach()

    teacher_kl_vals: torch.Tensor | None = None
    teacher_kl_idx: torch.Tensor | None = None
    if need_kl and teacher_corr is not None:
        with torch.no_grad():
            t_logits = F.linear(teacher_corr.to(head_weight.dtype), head_weight).float()
            if kl_topk > 0 and kl_topk < t_logits.shape[-1]:
                vals, idx = t_logits.topk(kl_topk, dim=-1)
                teacher_kl_vals = vals.detach()
                teacher_kl_idx = idx.detach()
            else:
                teacher_kl_vals = t_logits.detach()
                teacher_kl_idx = None

    return {
        "case": sample.get("case", "sample"),
        "anchor_ids": anchor_ids,
        "anchor_pos": anchor_pos,
        "target_tokens": target_tokens.to(device),
        "draft_tokens": draft_tokens.to(device),
        "has_target_tokens": bool(sample.get("has_target_tokens", False)),
        "h": h,
        "prev_tf": prev_tf,
        "prev_p1": prev_p1,
        "cs": cs,
        "ctx": ctx,
        "teacher_corr": teacher_corr,
        "teacher_kl_vals": teacher_kl_vals,
        "teacher_kl_idx": teacher_kl_idx,
    }


def compute_distill_loss(
    student_corr: torch.Tensor,
    target_tokens: torch.Tensor,
    head_weight: torch.Tensor,
    *,
    teacher_corr: torch.Tensor | None = None,
    teacher_kl_vals: torch.Tensor | None = None,
    teacher_kl_idx: torch.Tensor | None = None,
    ce_weight: float = 1.0,
    kl_weight: float = 0.5,
    kl_temp: float = 2.0,
    hidden_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute combined shifted CE + optional teacher KL + optional hidden-state MSE/cosine loss."""
    total_loss = student_corr.new_zeros((), dtype=torch.float32)
    parts: dict[str, float] = {}

    need_logits = ce_weight > 0.0 or (kl_weight > 0.0 and teacher_kl_vals is not None)
    student_logits: torch.Tensor | None = None
    if need_logits:
        student_logits = F.linear(student_corr.to(head_weight.dtype), head_weight).float()

    if ce_weight > 0.0 and student_logits is not None:
        ce = F.cross_entropy(student_logits.reshape(-1, student_logits.shape[-1]), target_tokens.reshape(-1))
        total_loss = total_loss + ce_weight * ce
        parts["ce"] = float(ce.detach().item())

    if kl_weight > 0.0 and teacher_kl_vals is not None and student_logits is not None:
        t = float(kl_temp)
        if teacher_kl_idx is not None:
            s_sub = student_logits.gather(-1, teacher_kl_idx)
            t_sub = teacher_kl_vals
        else:
            s_sub = student_logits
            t_sub = teacher_kl_vals
        log_p_s = F.log_softmax(s_sub / t, dim=-1)
        p_t = F.softmax(t_sub / t, dim=-1)
        kl = F.kl_div(log_p_s, p_t, reduction="batchmean") * (t * t)
        # Normalize per token slot (F.kl_div batchmean divides by dim 0 only).
        kl = kl / max(1, student_corr.shape[1])
        total_loss = total_loss + kl_weight * kl
        parts["kl"] = float(kl.detach().item())

    if hidden_weight > 0.0 and teacher_corr is not None:
        s_f = student_corr.float()
        t_f = teacher_corr.float()
        mse = F.mse_loss(s_f, t_f)
        cos = (1.0 - F.cosine_similarity(s_f, t_f, dim=-1)).mean()
        h_loss = mse + cos
        total_loss = total_loss + hidden_weight * h_loss
        parts["hidden_mse"] = float(mse.detach().item())
        parts["hidden_cos_loss"] = float(cos.detach().item())

    parts["total"] = float(total_loss.detach().item())
    return total_loss, parts


@torch.no_grad()
def evaluate_prepared(
    module: HiddenCorrectionModule,
    prepared_samples: Sequence[Mapping[str, Any]],
    embed_weight: torch.Tensor,
    head_weight: torch.Tensor,
) -> dict[str, Any]:
    """Evaluate exact autoregressive (or 1-pass parallel) slot agreement and accepted-prefix tau."""
    module.eval()
    matched_draft = matched_target = total_slots = 0
    total_anchors = emitted_target = 0
    cos_sum = 0.0
    cos_count = 0
    per_case: list[dict[str, Any]] = []

    for item in prepared_samples:
        res = module.generate(
            item["h"],
            item["anchor_ids"],
            embed_weight,
            head_weight,
            cs=item["cs"],
            ctx=item["ctx"],
            return_logits=False,
        )
        pred = res["draft_tokens"]
        draft_ref = item["draft_tokens"]
        target_ref = item["target_tokens"]
        m_draft = int((pred == draft_ref).sum().item())
        m_target = int((pred == target_ref).sum().item())
        slots = int(pred.numel())
        matched_draft += m_draft
        matched_target += m_target
        total_slots += slots

        prefix_len = (pred == target_ref).long().cumprod(dim=1).sum(dim=1)
        emitted_target += int((1 + prefix_len).sum().item())
        total_anchors += int(pred.shape[0])

        case_cos = None
        if item["teacher_corr"] is not None:
            c = F.cosine_similarity(res["corrected"].float(), item["teacher_corr"].float(), dim=-1)
            cos_sum += float(c.sum().item())
            cos_count += int(c.numel())
            case_cos = float(c.mean().item())

        per_case.append(
            {
                "case": item["case"],
                "top1_draft": m_draft,
                "top1_target": m_target,
                "slots": slots,
                "agreement": m_target / max(1, slots),
                "hidden_cosine": case_cos,
            }
        )

    return {
        "top1_draft": matched_draft,
        "top1_target": matched_target,
        "slots": total_slots,
        "agreement_draft": matched_draft / max(1, total_slots),
        "agreement_target": matched_target / max(1, total_slots),
        "tau_emitted": emitted_target / max(1, total_anchors),
        "hidden_cosine": (cos_sum / cos_count) if cos_count else None,
        "cases": per_case,
    }


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def resolve_dtype(dtype_arg: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype_arg]


def distill_hidden_correction(
    weights: Mapping[str, torch.Tensor],
    embed_weight: torch.Tensor,
    head_weight: torch.Tensor,
    dataset: Mapping[str, Any],
    *,
    mode: str = "mlp-only",
    adapter: str = "lora",
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    train_norms: bool = True,
    mlp_residual_boost: bool = False,
    steps: int = 40,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    warmup_steps: int = 5,
    grad_clip: float = 1.0,
    ce_weight: float = 1.0,
    kl_weight: float | None = None,
    kl_temp: float = 2.0,
    kl_topk: int = 256,
    hidden_weight: float | None = None,
    device: str | torch.device = "auto",
    dtype: str | torch.dtype = "bf16",
    eval_dataset: Mapping[str, Any] | None = None,
    seed: int = 230621,
    log_every: int = 10,
) -> dict[str, Any]:
    """Run targeted distillation on DFly2 `hidden_correction` and return trained module + checkpoint dict."""
    torch.manual_seed(seed)
    dev = resolve_device(device) if isinstance(device, str) else device
    compute_dtype = resolve_dtype(dtype) if isinstance(dtype, str) else dtype

    if kl_weight is None:
        kl_weight = 0.5
    if hidden_weight is None:
        hidden_weight = 1.0 if mode in ("mlp-only", "parallel-1pass") else 0.0

    # Keep embed_weight on CPU for O(1) low-VRAM lookup; place head_weight on compute device.
    head_dev = head_weight.to(device=dev, dtype=compute_dtype)
    final_norm_w = weights.get("model.final_norm.weight") if hasattr(weights, "get") else None
    if final_norm_w is None and "model.final_norm.weight" in getattr(weights, "entries", {}):
        final_norm_w = weights["model.final_norm.weight"]

    student = HiddenCorrectionModule(
        weights,
        mode=mode,
        adapter=adapter,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        train_norms=train_norms,
        mlp_residual_boost=mlp_residual_boost,
        compute_dtype=compute_dtype,
    ).to(dev)

    # Frozen full-HC teacher for KL and/or hidden-state supervision if needed.
    need_teacher = (kl_weight > 0.0 or hidden_weight > 0.0)
    teacher: HiddenCorrectionModule | None = None
    if need_teacher:
        # Instantiate frozen teacher if any sample lacks matching precomputed `teacher_corr_out`.
        raw_samples = list(dataset["samples"])
        if eval_dataset is not None:
            raw_samples = raw_samples + list(eval_dataset["samples"])
        needs_teacher_fwd = any(
            ("teacher_corr_out" not in s or s["teacher_corr_out"] is None)
            or ("draft_tokens" in s and not torch.equal(s["target_tokens"].long(), s["draft_tokens"].long()))
            for s in raw_samples
        )
        if needs_teacher_fwd:
            teacher = HiddenCorrectionModule(
                weights,
                mode="align",
                adapter="lora",
                lora_rank=0,
                train_norms=False,
                compute_dtype=compute_dtype,
            ).to(dev)
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad_(False)

    prepared_train = [
        _prepare_sample(
            s,
            embed_weight=embed_weight,
            head_weight=head_dev,
            teacher_module=teacher,
            final_norm_weight=final_norm_w,
            device=dev,
            compute_dtype=compute_dtype,
            need_ctx=not student.mlp_only,
            need_teacher_hidden=hidden_weight > 0.0,
            kl_topk=kl_topk,
            need_kl=kl_weight > 0.0,
        )
        for s in dataset["samples"]
        if int(s["anchor_ids"].numel()) > 0
    ]
    if not prepared_train:
        raise ValueError("Training dataset contains zero non-empty samples.")

    if eval_dataset is not None:
        prepared_eval = [
            _prepare_sample(
                s,
                embed_weight=embed_weight,
                head_weight=head_dev,
                teacher_module=teacher,
                final_norm_weight=final_norm_w,
                device=dev,
                compute_dtype=compute_dtype,
                need_ctx=not student.mlp_only,
                need_teacher_hidden=True,
                kl_topk=kl_topk,
                need_kl=False,
            )
            for s in eval_dataset["samples"]
            if int(s["anchor_ids"].numel()) > 0
        ]
    else:
        prepared_eval = prepared_train

    # Free teacher weights once teacher targets are cached.
    del teacher

    eval_before = evaluate_prepared(student, prepared_eval, embed_weight, head_dev)
    trainable_params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    def lr_multiplier(step_idx: int) -> float:
        if steps <= 1:
            return 1.0
        if warmup_steps > 0 and step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = float(step_idx - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    loss_history: list[dict[str, float]] = []
    t_start = time.monotonic()

    student.train()
    for step_idx in range(steps):
        optimizer.zero_grad(set_to_none=True)
        step_parts: dict[str, float] = {}
        n_items = len(prepared_train)
        for item in prepared_train:
            prev_ids = item["prev_p1"] if student.parallel_1pass else item["prev_tf"]
            prev_emb = embed_weight[prev_ids.to(embed_weight.device)].to(device=dev, dtype=compute_dtype)
            student_corr = student.forward_teacher_forced(
                item["h"], prev_emb, cs=item["cs"], ctx=item["ctx"]
            )
            loss, parts = compute_distill_loss(
                student_corr,
                item["target_tokens"],
                head_dev,
                teacher_corr=item["teacher_corr"],
                teacher_kl_vals=item["teacher_kl_vals"],
                teacher_kl_idx=item["teacher_kl_idx"],
                ce_weight=ce_weight,
                kl_weight=kl_weight,
                kl_temp=kl_temp,
                hidden_weight=hidden_weight,
            )
            (loss / n_items).backward()
            for k, v in parts.items():
                step_parts[k] = step_parts.get(k, 0.0) + v / n_items

        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
        optimizer.step()
        scheduler.step()
        step_parts["step"] = float(step_idx + 1)
        step_parts["lr"] = float(optimizer.param_groups[0]["lr"])
        loss_history.append(step_parts)
        if log_every > 0 and ((step_idx + 1) % log_every == 0 or step_idx == 0 or step_idx + 1 == steps):
            print(json.dumps(step_parts), flush=True)

    elapsed_s = time.monotonic() - t_start
    eval_after = evaluate_prepared(student, prepared_eval, embed_weight, head_dev)

    checkpoint_obj: dict[str, Any] = {
        "format": "dfly2_distill_hc_v1",
        "mode": mode,
        "adapter": adapter,
        "mlp_only": student.mlp_only,
        "parallel_1pass": student.parallel_1pass,
        "lora_rank": student.lora_rank,
        "lora_alpha": student.lora_alpha,
        "train_norms": train_norms,
        "mlp_residual_boost": mlp_residual_boost,
        "trainable_params": student.trainable_parameter_count(),
        "merged_weights": student.merged_hf_weights(),
        "adapter_state": student.compact_adapter_state(),
        "metrics": {
            "initial_loss": loss_history[0]["total"] if loss_history else None,
            "final_loss": loss_history[-1]["total"] if loss_history else None,
            "loss_history": loss_history,
            "elapsed_s": round(elapsed_s, 3),
            "eval_before": eval_before,
            "eval_after": eval_after,
        },
    }
    return {"module": student, "checkpoint": checkpoint_obj}


def save_distill_checkpoint(
    checkpoint_obj: Mapping[str, Any], out_path: Path, *, lora_only: bool = False
) -> Path:
    """Save distillation checkpoint (`.pt`), optionally stripping `merged_weights` for tiny LoRA files."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(checkpoint_obj)
    if lora_only:
        payload.pop("merged_weights", None)
        payload["lora_only"] = True
    torch.save(payload, out_path)
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    from dfly2_ref import Weights
    from dump_fixtures import target_weights

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_DIR, help="DFly2 HF checkpoint directory.")
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET_DIR, help="Target BF16 release directory.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_FIXTURE_ROOT,
        help="Training dataset (.pt, .jsonl, or fixture directory).",
    )
    parser.add_argument("--eval-dataset", type=Path, help="Optional separate eval dataset / fixture directory.")
    parser.add_argument("--mode", choices=MODES, default="mlp-only")
    parser.add_argument("--adapter", choices=ADAPTERS, default="lora")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=float, default=64.0)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--no-train-norms", action="store_true")
    parser.add_argument("--mlp-residual-boost", action="store_true")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ce-weight", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=None)
    parser.add_argument("--kl-temp", type=float, default=2.0)
    parser.add_argument("--kl-topk", type=int, default=256)
    parser.add_argument("--hidden-weight", type=float, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=230621)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True, help="Output `.pt` checkpoint path.")
    parser.add_argument("--lora-only", action="store_true", help="Save compact LoRA factors only (no merged weights).")
    args = parser.parse_args(argv)

    w = Weights.draft(args.model)
    target = target_weights(args.target)
    train_ds = load_trace_dataset(args.dataset)
    eval_ds = load_trace_dataset(args.eval_dataset) if args.eval_dataset is not None else None

    result = distill_hidden_correction(
        w,
        target["embed.weight"],
        target["head.weight"],
        train_ds,
        mode=args.mode,
        adapter=args.adapter,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        train_norms=not args.no_train_norms,
        mlp_residual_boost=args.mlp_residual_boost,
        steps=args.steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        ce_weight=args.ce_weight,
        kl_weight=args.kl_weight,
        kl_temp=args.kl_temp,
        kl_topk=args.kl_topk,
        hidden_weight=args.hidden_weight,
        device=args.device,
        dtype=args.dtype,
        eval_dataset=eval_ds,
        seed=args.seed,
        log_every=args.log_every,
    )
    ckpt = result["checkpoint"]
    ckpt["source_model"] = str(args.model)
    save_distill_checkpoint(ckpt, args.out, lora_only=args.lora_only)

    summary = {
        "out": str(args.out),
        "mode": ckpt["mode"],
        "adapter": ckpt["adapter"],
        "trainable_params": ckpt["trainable_params"],
        "initial_loss": ckpt["metrics"]["initial_loss"],
        "final_loss": ckpt["metrics"]["final_loss"],
        "elapsed_s": ckpt["metrics"]["elapsed_s"],
        "eval_before": {
            k: ckpt["metrics"]["eval_before"][k]
            for k in ("top1_target", "slots", "agreement_target", "tau_emitted", "hidden_cosine")
        },
        "eval_after": {
            k: ckpt["metrics"]["eval_after"][k]
            for k in ("top1_target", "slots", "agreement_target", "tau_emitted", "hidden_cosine")
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
