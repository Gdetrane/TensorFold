"""CPU PyTorch inference oracle for the exported AngelSlim DFly2-B6 text drafter.

Call draft_round with real target embedding/head weights and the target state at
anchor-1. Window keys are chronological and right-aligned at the anchor. The
global plane contains already decoded, rotated latents, addressed by absolute ID.
"""
from functools import lru_cache
import math

import torch
import torch.nn.functional as F

from inspect_checkpoint import checkpoint, shard_entries

BF = torch.bfloat16
EPS = 1e-20
MASK_ID = 128799
DTYPES = {"U8": torch.uint8, "F32": torch.float32, "BF16": BF, "I8": torch.int8, "F8_E8M0": torch.uint8}


class Weights:
    """File-backed CPU views. Packed FP4 and E8M0 can both be read as raw bytes."""
    def __init__(self, entries):
        self.entries = entries
        self.files = {}

    @classmethod
    def draft(cls, directory):
        return cls(checkpoint(directory))

    @classmethod
    def target(cls, embed_shard, head_shard):
        entries = {k: shard_entries(p, validate=False)[k] for k, p in
                   (("embed.weight", embed_shard), ("head.weight", head_shard))}
        for k, e in entries.items():
            if e.dtype != "BF16" or e.shape != (129280, 5120):
                raise ValueError(f"expected full BF16 target {k}, got {e.dtype} {e.shape}")
        return cls(entries)

    def __getitem__(self, name):
        e = self.entries[name]
        if e.path not in self.files:
            self.files[e.path] = torch.from_file(str(e.path), size=e.path.stat().st_size,
                                                 dtype=torch.uint8)
        return self.files[e.path].narrow(0, e.offset, e.size).view(DTYPES[e.dtype]).view(e.shape)


@lru_cache(maxsize=1)
def _packed_pairs():
    byte = torch.arange(256)
    codes = torch.stack((byte & 15, byte >> 4), dim=-1)
    magnitude = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])[codes & 7]
    return torch.where(codes >= 8, -magnitude, magnitude)


def mxfp4(packed, scales):
    """FP32 [N,K], one E8M0 scale per row and group of 16 packed bytes."""
    packed, scales = packed.view(torch.uint8), scales.view(torch.uint8)
    if packed.ndim != 2 or packed.shape != (scales.shape[0], scales.shape[1] * 16):
        raise ValueError("expected [N,K/2] codes and [N,K/32] scales")
    decoded = _packed_pairs().index_select(0, packed.reshape(-1).long()).view(*scales.shape, 32)
    factors = torch.exp2(scales.float() - 127).masked_fill(scales == 255, float("nan"))
    return (decoded * factors.unsqueeze(-1)).flatten(1)


def norm(x, w, mla=False):
    f = x.float()
    unit = f * torch.rsqrt(f.square().mean(-1, keepdim=True) + EPS)
    # DFlashRMSNorm rounds the unit vector before the gain. DSV41RMSNorm
    # multiplies the gain in FP32 and then rounds. They differ on real weights.
    return (unit * w).to(x.dtype) if mla else unit.to(x.dtype) * w


def rope_cs(pos):
    freq = 160000. ** (torch.arange(0, 64, 2).float() / 64)
    def turns(beta):
        return 64 * math.log(65536 / (beta * 2 * math.pi)) / (2 * math.log(160000))
    lo, hi = math.floor(turns(32)), math.ceil(turns(1))
    keep = 1 - ((torch.arange(32).float() - lo) / (hi - lo)).clamp(0, 1)
    inv = (1 / (16 * freq)) * (1 - keep) + (1 / freq) * keep
    angles = pos.float().unsqueeze(-1) * inv
    return angles.cos(), angles.sin()


def rotate(x, cs, inverse=False):
    cos, sin = cs
    if cos.ndim < x.ndim:
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    if inverse:
        sin = -sin
    a, b = x[..., -64:].float().unflatten(-1, (32, 2)).unbind(-1)
    tail = torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)
    return torch.cat((x[..., :-64], tail.to(x.dtype)), -1)


def attention(q, keys, valid, sink):
    """One zero-valued sink per head. q[B,S,H,D], keys[B,N,D], valid[B,N]."""
    gathered = keys[:, None].expand(-1, q.size(1), -1, -1).contiguous().float()
    scores = (q.float() @ gathered.transpose(-1, -2)) * q.size(-1)**-.5
    scores.masked_fill_(~valid[:, None, None, :], -torch.inf)
    sink = sink.view(1, 1, -1, 1).expand(*scores.shape[:-1], 1)
    probs = torch.cat((scores, sink), dim=-1).softmax(-1)[..., :-1]
    return (probs @ gathered).to(q.dtype)


def gated_block(q, keys, ctx_read, alive, rel, sink, gate_logits, gate_bias, first_slot=0):
    """Causal gated attention on physical query slots starting at first_slot."""
    slots = torch.arange(first_slot, first_slot + q.size(1))
    distance = slots[:, None] - torch.arange(keys.size(1))
    logits = torch.einsum("bshd,bnd->bhsn", q.float(), keys.float()) * q.size(-1)**-.5
    logits += rel[:, distance.clamp_min(0)]
    logits.masked_fill_(distance < 0, torch.finfo(logits.dtype).min)
    total = torch.logaddexp(logits.logsumexp(-1, keepdim=True), sink.view(1, -1, 1, 1))
    read = torch.einsum("bhsn,bnd->bshd", (logits - total).exp(), keys.float())
    gate = (gate_logits.float() + gate_bias[:, slots].T).tanh()
    return (torch.where(alive[:, None, None, None], ctx_read.float(), 0.) +
            gate[..., None] * read).to(q.dtype)


def gated_read(q, cache, ctx_read, alive, rel, sink, gate_logits, gate_bias, slot):
    """Single-query kernel oracle. Column zero of the cache contains the anchor."""
    return gated_block(q[:, None], cache[:, :slot+1], ctx_read[:, None], alive, rel, sink,
                       gate_logits[:, None], gate_bias, first_slot=slot)[:, 0]


def linear(w, prefix, x):
    return F.linear(x, w[prefix + ".weight"])


def query(w, prefix, x, cs, down):
    q = norm(linear(w, prefix + down, x), w[prefix + "q_norm.weight"], mla=True)
    return rotate(linear(w, prefix + "wq_b", q).unflatten(-1, (64, 512)), cs)


def grouped_out(w, prefix, read, cs):
    groups = rotate(read, cs, inverse=True).unflatten(-2, (8, 8)).flatten(-2)
    weight = w[prefix + "wo_a.weight"].view(8, 1024, 4096)
    return linear(w, prefix + "wo_b", torch.einsum("...gd,grd->...gr", groups, weight).flatten(-2))


def hc_mixes(w, prefix, h):
    x = h.flatten(-2).float()
    v = F.linear(x, w[prefix + "_fn"]) * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
    scale, base = w[prefix + "_scale"], w[prefix + "_base"]
    pre = (v[..., :4] * scale[0] + base[:4]).sigmoid() + 1e-6
    post = 2 * (v[..., 4:8] * scale[1] + base[4:8]).sigmoid()
    comb = (v[..., 8:] * scale[2] + base[8:]).unflatten(-1, (4, 4))
    comb = comb.softmax(-1) + 1e-6
    comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
    for _ in range(19):
        comb = comb / (comb.sum(-1, keepdim=True) + 1e-6)
        comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
    return pre, post, comb


def hc_pre(h, pre):
    return torch.einsum("...k,...kd->...d", pre, h.float()).to(h.dtype)


def hc_post(h, out, post, comb):
    mixed = torch.einsum("...jk,...jd->...kd", comb, h.float())
    return (post[..., None] * out.float().unsqueeze(-2) + mixed).to(h.dtype)


def route(x, weight, bias):
    scores = F.softplus(F.linear(x.float(), weight.float())).sqrt()
    idx = (scores + bias).topk(3).indices
    selected = scores.gather(-1, idx)
    return idx, ((selected / (selected.sum(-1, keepdim=True) + 1e-20)) * 1.5).to(x.dtype)


def swiglu(gate, up):
    return F.silu(gate.clamp(max=10)) * up.clamp(-10, 10)


def moe(w, prefix, rows):
    x = rows.flatten(0, 1)
    idx, prob = route(x, w[prefix + "gate.weight"], w[prefix + "gate.bias"])
    out = torch.zeros_like(x)
    for e in idx.unique().tolist():
        row, choice = torch.where(idx == e)
        p = f"{prefix}experts.{e}."
        def project(name, values):
            weight = mxfp4(w[p + name + ".weight"], w[p + name + ".scale"])
            return F.linear(values, weight.to(values.dtype))
        inputs = x[row]
        acts = swiglu(project("w1", inputs), project("w3", inputs))
        out[row] += project("w2", acts) * prob[row, choice, None]
    p = prefix + "shared_experts."
    shared = linear(w, p + "w2", swiglu(linear(w, p + "w1", x), linear(w, p + "w3", x)))
    return (out + shared).reshape_as(rows)


def context_keys(ring, plane, ids, anchor):
    """Distinct window/global planes. Keep overlapping positions in both."""
    valid = (ids >= 0) & (ids < anchor[:, None])
    if valid.any() and ids[valid].max() >= plane.size(1):
        raise ValueError("visible sparse ID outside stored global plane")
    ix = torch.where(valid, ids, 0)
    sparse = (plane.gather(1, ix[..., None].expand(-1, -1, plane.size(-1))) if plane.size(1)
              else plane.new_zeros((*ix.shape, plane.size(-1))))
    window_pos = anchor[:, None] - ring.size(1) + torch.arange(ring.size(1))
    return torch.cat((sparse, ring), 1), torch.cat((valid, window_pos >= 0), 1)


def backbone_layer(w, layer, h, collapsed, ctx, cs):
    p = f"model.layers.{layer}."
    a = p + "attn."
    x = norm(collapsed, w[p + "attn_norm.weight"])
    q = query(w, a, x, cs, "wq_a")
    block = rotate(norm(linear(w, a + "wkv", x), w[a + "kv_norm.weight"], mla=True), cs)
    keys, valid = ctx
    read = attention(q, torch.cat((keys, block), 1), F.pad(valid, (0, 6), value=True),
                     w[a + "attn_sink"])
    pre, post, comb = hc_mixes(w, p + "hc_attn", h)
    h = hc_post(h, grouped_out(w, a, read, cs), post, comb)
    next_pre, post, comb = hc_mixes(w, p + "hc_ffn", h)
    x = norm(hc_pre(h, pre), w[p + "ffn_norm.weight"])
    h = hc_post(h, moe(w, p + "ffn.", x), post, comb)
    return h, hc_pre(h, next_pre)


@torch.inference_mode()
def draft_round(w, target, anchor_ids, anchor_pos, prev_hidden, rings, plane, indices):
    """Return BF16 intermediate probes and five greedy token IDs per stream."""
    if len(rings) != 3 or len(indices) != 3:
        raise ValueError("expected target layers 28, 32 and 36")
    embed = target["embed.weight"]
    tokens = anchor_ids[:, None].expand(-1, 6).clone()
    tokens[:, 1:] = MASK_ID
    x = embed[tokens]
    p = "model.mtp_fusion."
    fused = linear(w, p + "eh_proj", torch.cat((norm(x[:, 0], w[p + "enorm.weight"]),
                                                norm(prev_hidden, w[p + "hnorm.weight"])), -1))
    x[:, 0] += fused * w[p + "gate"]
    probes = {"step_inputs": x}
    cs = rope_cs(anchor_pos[:, None] + torch.arange(6))
    h = x.unsqueeze(-2).expand(-1, -1, 4, -1)
    for layer in range(3):
        ctx = context_keys(rings[layer], plane, indices[layer], anchor_pos)
        h, x = backbone_layer(w, layer, h, x, ctx, cs)
        probes[f"layer_{layer}_out"] = x
    h = probes["final_norm"] = norm(x, w["model.final_norm.weight"])
    p = "model.hidden_correction."
    a = p + "attention."
    keys, valid = ctx  # The correction borrows target layer 36.
    # Keep the trained six-slot GEMM/reduction geometry, even on CPU. The five
    # argmax decisions are serial. Future predecessor placeholders cannot affect
    # the current slot under the causal mask.
    prev = anchor_ids[:, None].expand(-1, 6).clone()
    hn = norm(h, w[p + "hidden_norm.weight"])
    predictions = []
    # AngelSpec reuses the backbone's key list, masking the six draft entries.
    keys = F.pad(keys, (0, 0, 0, 6))
    valid = F.pad(valid, (0, 6), value=False)
    for slot in range(1, 6):
        inputs = torch.cat((hn, norm(embed[prev], w[p + "embed_norm.weight"])), -1)
        cache = rotate(norm(linear(w, a + "kv_in", inputs), w[a + "kv_norm.weight"], mla=True), cs)
        q = query(w, a, inputs, cs, "q_in")
        ctx_read = attention(q, keys, valid, w[a + "attn_sink"])
        read = gated_block(q, cache, ctx_read, valid.any(-1), w[a + "block_rel_bias"],
                           w[a + "block_sink"], linear(w, a + "block_gate", inputs),
                           w[a + "block_gate_bias"])
        delta = linear(w, p + "down_proj", F.silu(linear(w, p + "gate_proj", inputs)) *
                       linear(w, p + "up_proj", inputs))
        corrected = h + (delta + grouped_out(w, a, read, cs))
        probes[f"corr_step_{slot - 1}_out"] = corrected[:, slot]
        token = F.linear(corrected[:, slot], target["head.weight"]).argmax(-1)
        if slot < 5:
            prev[:, slot+1] = token
        predictions.append(token)
    probes["draft_tokens"] = torch.stack(predictions, 1)
    return probes
