"""Write deterministic little-endian kernel and full-checkpoint inference fixtures."""
import argparse
import ctypes
import hashlib
import json
import math
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from dfly2_ref import BF, Weights, attention, draft_round, gated_read, mxfp4, swiglu
from hc_mxfp4 import quantize_bf16, weight_key
from inspect_checkpoint import DEFAULT_MODEL

SCRATCH = Path("/home/giorgio/.gemini/antigravity-cli/brain/61570494-2c4c-473f-9ec5-f410d33ecbaf/scratch/dfly2")
TARGET = Path("/mnt/truenas_nfs/models/deepseek-v41-flash-1017-release")
SEED = 230621
E2E_CASES = ((1, 47), (4, 47), (2, 300), (1, 2113), (4, 2113))


def raw_bytes(t):
    """A zero-copy CPU byte view for the duration of a synchronous write."""
    if not t.is_contiguous() or t.device.type != "cpu":
        raise ValueError("expected a contiguous CPU tensor")
    return memoryview((ctypes.c_ubyte * t.nbytes).from_address(t.data_ptr())).cast("B")


def write_fixture(path, tensors, **metadata):
    import sys
    if sys.byteorder != "little":
        raise ValueError("fixture writer requires a little-endian host")
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(format=1, endian="little", order="C", seed=SEED, **metadata, tensors={})
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / path.name
        tmp.mkdir()
        for name, tensor in tensors.items():
            t = tensor.contiguous()
            data = raw_bytes(t)
            filename = name + ".bin"
            (tmp / filename).write_bytes(data)
            manifest["tensors"][name] = dict(file=filename, dtype=str(t.dtype).split(".")[-1],
                shape=list(t.shape), nbytes=t.nbytes, sha256=hashlib.sha256(data).hexdigest())
        encoded = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
        (tmp / "manifest.json").write_text(encoded)
        if path.exists():
            if (path / "manifest.json").read_text() != encoded:
                raise FileExistsError(f"different fixture already exists: {path}")
            for info in manifest["tensors"].values():
                with (path / info["file"]).open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
                        raise ValueError(f"corrupt fixture: {f.name}")
        else:
            tmp.rename(path)
    print(path, flush=True)


def load_fixture(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    result = {}
    for name, info in manifest["tensors"].items():
        path = directory / info["file"]
        if path.stat().st_size != info["nbytes"]:
            raise ValueError(f"wrong file size: {path}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"wrong digest: {path}")
        shape = info["shape"]
        result[name] = torch.from_file(str(path), size=math.prod(shape),
                                       dtype=getattr(torch, info["dtype"])).reshape(shape)
    return result


def gate_stripes(w1, w3, stripe):
    """[row,Kbytes] x 2 -> [row,Kbytes/stripe,2,stripe] (B1 gate/up ABI)."""
    return torch.stack([x.reshape(x.size(0), -1, stripe) for x in (w1, w3)], dim=2)


def hc_linear_fixture(w, root):
    key = weight_key("gate_proj")
    weight = w[key][:8]
    n, k = weight.shape
    codes, scales = quantize_bf16(raw_bytes(weight), weight.shape)
    codes = torch.frombuffer(codes, dtype=torch.uint8).view(n, k // 2)
    scales = torch.frombuffer(scales, dtype=torch.uint8).view(n, k // 32)
    decoded = mxfp4(codes, scales)
    x = torch.randn(4, k, generator=torch.Generator().manual_seed(SEED)).to(BF)
    expected = F.linear(x.double(), decoded.double())
    tensors = {"codes": codes, "scales": scales, "x": x,
               "out_f32": expected.float(), "out_bf16": expected.to(BF)}
    for tag, xx, ww in zip(("wh", "we"), x.chunk(2, 1), decoded.chunk(2, 1)):
        tensors[tag + "_out_f32"] = F.linear(xx.double(), ww.double()).float()
    write_fixture(root / "hc_linear_fixture", tensors, weight=key, rank=0, first_row=0,
                  k=k, n=n, weight_max_abs=float((decoded - weight).abs().max()),
                  weight_cosine=float(F.cosine_similarity(weight.flatten().double(),
                                                          decoded.flatten().double(), dim=0)))


def moe_fixture(w, root):
    # First four real experts, rank 0, full production D and local I. Compact IDs
    # make repeated and independently permuted routes cheap to replay on a GPU.
    banks = {k: [] for k in ("gate_up_codes", "gate_up_scales", "down_codes", "down_scales")}
    weights = []
    for e in range(4):
        p = f"model.layers.0.ffn.experts.{e}."
        matrices = []
        for part, tag, stripe in (("weight", "codes", 128), ("scale", "scales", 8)):
            g, u = (w[p + name + "." + part][:1152].view(torch.uint8) for name in ("w1", "w3"))
            down = w[p + "w2." + part].chunk(2, 1)[0].view(torch.uint8)
            banks["gate_up_" + tag].append(gate_stripes(g, u, stripe))
            banks["down_" + tag].append(down)
            matrices.append((g, u, down))
        weights.append([mxfp4(code, sc) for code, sc in zip(*matrices)])
    tensors = {name: torch.stack(parts) for name, parts in banks.items()}
    gen = torch.Generator().manual_seed(SEED)
    for r in (6, 24):
        x = (4 * torch.randn(r, 5120, generator=gen)).to(BF)
        idx = torch.rand(r, 4, generator=gen).topk(3).indices
        route = torch.rand(r, 3, generator=gen).softmax(-1) * 1.5
        act = torch.empty(r, 3, 1152)
        down_out = torch.empty(r, 3, 5120)
        for e, (g, u, down) in enumerate(weights):
            rows, picks = torch.where(idx == e)
            inp = x[rows].float()
            act[rows, picks] = swiglu(F.linear(inp, g), F.linear(inp, u))
            down_out[rows, picks] = F.linear(act[rows, picks].to(BF).float(), down)
        expected = (down_out * route.unsqueeze(-1)).sum(1)
        tensors.update({f"R{r}_{key}": value for key, value in dict(x=x, pick=idx.int(),
            route=route, gate_up_fp32=act, gate_up_bf16=act.to(BF), down_fp32=expected,
            down_bf16=expected.to(BF)).items()})
    write_fixture(root / "mxfp4_moe_fixture", tensors, layer=0, rank=0, expert_ids=list(range(4)),
                  gate_up_layout="expert,local_inter,K_stripe,projection,byte",
                  down_layout="expert,out,byte", topk=3, shared="absent")


def attn_fixture(w, root):
    gen = torch.Generator().manual_seed(SEED)
    def rand(*shape):
        return torch.randn(*shape, generator=gen).to(BF)
    rows, heads, splits = 6, 32, 8
    q, window, sparse, block = rand(rows, heads, 512), rand(128, 512), rand(512, 512), rand(6, 512)
    ctx = torch.cat((window, sparse))
    sink = w["model.layers.0.attn.attn_sink"][:heads]
    # Mirror r23b _sparse_attn_part / _attn_step. Each 32-key tile
    # updates its split's FP32 max and denominator. The value dot consumes
    # BF16-rounded probabilities relative to the *running* maximum.
    pm, pl, po = [], [], []
    tiles = ctx.split(32)
    for split in range(splits):
        mx = torch.full((rows, heads), -1e30)
        den = torch.zeros_like(mx)
        acc = torch.zeros(rows, heads, 512)
        for tile in tiles[split::splits]:
            kl, kh = tile.float().chunk(2, -1)
            ql, qh = q.float().chunk(2, -1)
            scores = ((ql @ kl.T) + (qh @ kh.T)) * 512**-.5
            next_mx = torch.maximum(mx, scores.amax(-1))
            alpha = (mx - next_mx).exp()
            prob = (scores - next_mx[..., None]).exp()
            den = den * alpha + prob.sum(-1)
            acc = acc * alpha[..., None] + prob.to(BF).float() @ tile.float()
            mx = next_mx
        pm.append(mx)
        pl.append(den)
        po.append(acc)
    def physical(parts):
        return torch.stack(parts, 2).unflatten(1, (heads // 16, 16)).transpose(2, 3).contiguous()
    keys = torch.cat((ctx, block))[None]
    dense = attention(q[None], keys, torch.ones(1, keys.size(1), dtype=torch.bool), sink)[0]
    # Independent high-precision reduction of the actual supplied partials.
    block_scores = (q.double() @ block.double().T) * 512**-.5
    maximum = torch.stack((*pm, block_scores.amax(-1), sink.expand(rows, -1))).amax(0)
    exp_block = (block_scores - maximum[..., None]).exp()
    total = (sink - maximum).exp() + exp_block.sum(-1)
    numerator = exp_block @ block.double()
    for m, l, o in zip(pm, pl, po):
        alpha = (m - maximum).exp()
        total += l * alpha
        numerator += o * alpha[..., None]
    merged = (numerator / total[..., None]).to(BF)
    tensors = dict(pm=physical(pm), pl=physical(pl), po=physical(po), q=q, window=window,
                   sparse=sparse, kv_blk=block[None], attn_sink=sink, merged=merged, dense_ideal=dense)
    a = "model.hidden_correction.attention."
    rel, bsink, bias = (w[a+k][:heads] for k in ("block_rel_bias", "block_sink", "block_gate_bias"))
    alive = torch.tensor([True, False])
    cache = rand(2, 6, 512)
    tensors.update(cache=cache, alive=alive.byte(), rel_bias=rel, block_sink=bsink, gate_bias=bias)
    for k in range(5):
        slot = k + 1
        query, ctx_read, logits = rand(2, heads, 512), rand(2, heads, 512), rand(2, heads)
        out = gated_read(query, cache, ctx_read, alive, rel, bsink, logits, bias, slot)
        tensors.update({f"k{k}_{key}": t for key, t in dict(q=query, ctx=ctx_read,
                        gate_logits=logits, out=out).items()})
    write_fixture(root / "dfly2_attn_fixture", tensors, head_block=16, splits=splits,
                  physical_slots=[1,2,3,4,5], prefix_key_zero="anchor", cache_stride=6)


def round_inputs(batch, length):
    gen = torch.Generator().manual_seed(SEED + length)
    # Generate each stream independently so stream 0 has the same inputs for B1 and B4.
    streams = []
    for b in range(batch):
        anchor = length - b
        if length > 128:
            picks = torch.stack([torch.randperm(anchor, generator=gen)[:512] for _ in range(3)])
            ids = F.pad(picks, (0, 512 - picks.size(1)), value=-1)
        else:
            ids = torch.empty(3, 0, dtype=torch.int64)
        streams.append((torch.randint(3, 128000, (), generator=gen), torch.tensor(anchor),
                        torch.randn(5120, generator=gen).to(BF),
                        torch.randn(3, min(128, length), 512, generator=gen).to(BF),
                        torch.randn(length, 512, generator=gen).to(BF), ids))
    return tuple(torch.stack(items, dim=(1 if i in (3, 5) else 0))
                 for i, items in enumerate(zip(*streams)))


def target_weights(directory):
    return Weights.target(directory / "model-00002-of-00048.safetensors",
                          directory / "model-00043-of-00048.safetensors")


def e2e_fixture(w, target, root):
    for b, length in E2E_CASES:
        inputs = round_inputs(b, length)
        probes = draft_round(w, target, *inputs)
        tensors = dict(zip(("anchor_ids", "anchor_pos", "prev_hidden", "rings", "plane", "indices"),
                           inputs))
        tensors.update(probes)
        write_fixture(root / "dfly2_e2e_fixture" / f"B{b}_L{length}", tensors,
            checkpoint="AngelSlim/DS-V4.1-Flash-DFly2-B6", target="DeepSeek-V4.1-Flash-1017 release BF16",
            target_state="seeded synthetic post-RoPE latents and post-norm previous hidden",
            ring_layout="layer,batch,chronological right-aligned window,channel",
            sparse_layout="shared batch,absolute position,channel", layer_out="post-FFN mHC collapse",
            torch_version=str(torch.__version__), threads=torch.get_num_threads())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--target", type=Path, default=TARGET)
    parser.add_argument("--out", type=Path, default=SCRATCH / "fixtures")
    parser.add_argument("--kind", choices=("all", "moe", "attn", "e2e", "hc-linear"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(6)
    with torch.inference_mode():
        model = Weights.draft(args.model)
        if args.kind in ("hc-linear", "all"):
            hc_linear_fixture(model, args.out)
        if args.kind in ("moe", "all"):
            moe_fixture(model, args.out)
        if args.kind in ("attn", "all"):
            attn_fixture(model, args.out)
        if args.kind in ("e2e", "all"):
            e2e_fixture(model, target_weights(args.target), args.out)
