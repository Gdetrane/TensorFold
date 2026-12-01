"""Replay fixtures through an independent checkout of the published AngelSpec model on CPU.

Pass --source pointing at Tencent/AngelSpec@9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee.
Only the development cross-check requires transformers and the upstream source tree.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import torch
import torch.nn.functional as F
from torch.distributed.checkpoint.quantized_hf_storage import QuantizedHuggingFaceStorageReader

from dfly2_ref import BF, Weights
from dump_fixtures import E2E_CASES, SCRATCH, TARGET, load_fixture, target_weights
from inspect_checkpoint import DEFAULT_MODEL


class ExpertBank(torch.nn.Module):
    """Use upstream PyTorch MXFP4 decoding on demand to bound CPU resident memory."""
    def __init__(self, w, prefix, proj):
        super().__init__()
        self.w, self.prefix, self.proj = w, prefix, proj

    @property
    def weight(self):
        return self

    def __getitem__(self, expert):
        p = f"{self.prefix}.{expert}.{self.proj}."
        code, sc = self.w[p + "weight"].view(torch.uint8), self.w[p + "scale"]
        n, kbytes = code.shape
        request = SimpleNamespace(storage_offsets=(0, 0, 0), lengths=(1, n, 2*kbytes))
        dense = QuantizedHuggingFaceStorageReader._dequantize_tensor_mxfp4(
            SimpleNamespace(target_dtype=torch.float32), code.reshape(1, n, -1, 16),
            sc.unsqueeze(0), request, 0, 0)
        return dense[0].to(BF).T


def upstream_model(source, w, target):
    # Load original draft modules without importing the distributed trainer,
    # inference services or their GPU-only optional dependencies in package __init__.
    for name in ("angelspec", "angelspec.models", "angelspec.models.draft",
                 "angelspec.models.ops", "angelspec.utils"):
        mod = ModuleType(name)
        mod.__path__ = [str(source.joinpath(*name.split(".")))]
        sys.modules[name] = mod
    from angelspec.models.draft.dfly2 import DFly2Config, DFly2DraftModel
    config = json.loads((source / "angelspec/config/dfly2_dsv41_flash_draft_config.json").read_text())
    config.update(enable_confidence_head=False, attentive_correction_block_keys=True,
                  attentive_correction_block_mode="gated", dsa_backend="torch")
    with torch.device("meta"):
        model = DFly2DraftModel(DFly2Config(**config))
    for j, layer in enumerate(model.layers):
        for name, proj in (("gate", "w1"), ("up", "w3"), ("down", "w2")):
            setattr(layer.mlp, f"experts_{name}_proj",
                    ExpertBank(w, f"model.layers.{j}.ffn.experts", proj))
    state = {}
    for name in model.state_dict():
        key = "model." + name
        for before, after in (
            ("self_attn.", "attn."), ("input_layernorm.", "attn_norm."),
            ("post_attention_layernorm.", "ffn_norm."), ("mlp.router.gate.", "ffn.gate."),
            ("mlp.expert_bias", "ffn.gate.bias"), ("mlp.shared_mlp.gate_proj.", "ffn.shared_experts.w1."),
            ("mlp.shared_mlp.up_proj.", "ffn.shared_experts.w3."),
            ("mlp.shared_mlp.down_proj.", "ffn.shared_experts.w2.")
        ):
            key = key.replace(before, after)
        state[name] = target["embed.weight"] if name == "embed_tokens.weight" else w[key]
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def predictions(model, target, cell):
    anchor, pos = cell["anchor_ids"], cell["anchor_pos"]
    positions = pos[:, None] + torch.arange(6)
    ids = F.pad(anchor[:, None], (0, 5), value=model.mask_token_id)
    x = model.embed_tokens(ids) + model.mtp_fusion(model.embed_tokens(anchor), cell["prev_hidden"], 6)
    probes = {"step_inputs": x}
    keys, lists = [], []
    for j, layer in enumerate(model.layers):
        ring, plane, sparse = cell["rings"][j], cell["plane"], cell["indices"][j]
        latent = torch.cat((ring, plane), 1)
        r = torch.arange(ring.size(1)).expand(anchor.numel(), -1)
        r = r.masked_fill(r < ring.size(1) - pos[:, None], -1)
        candidates = (sparse + ring.size(1)).masked_fill((sparse < 0) | (sparse >= pos[:, None]), -1)
        context = torch.cat((candidates, r), 1)
        block = latent.size(1) + torch.arange(6).expand(anchor.numel(), 6)
        lists.append(torch.cat((context, block), 1)[:, None].expand(-1, 6, -1))
        keys.append(latent)
    handles = []
    for j, layer in enumerate(model.layers):
        def record(module, inputs, outputs, index=j):
            probes[f"layer_{index}_out"] = outputs[1]
        handles.append(layer.register_forward_hook(record))
    try:
        h = probes["final_norm"] = model(None, None, positions, None, noise_embedding=x,
                                         sparse_kv_indices=lists, context_latents=keys)
    finally:
        for handle in handles:
            handle.remove()
    prev = anchor[:, None].expand(-1, 6).clone()
    ctx = dict(position_ids=positions, latent=keys[-1], block_size=6,
               indices=lists[-1].masked_fill(lists[-1] >= keys[-1].size(1), -1))
    tokens = []
    for s in range(1, 6):
        # Run the original six-slot correction. Causality makes future predecessor
        # placeholders irrelevant and preserves the anchor's key and trained biases.
        y = model.hidden_correction(h, model.embed_tokens(prev), context=ctx)[:, s]
        probes[f"corr_step_{s-1}_out"] = y
        token = F.linear(y, target["head.weight"]).argmax(-1)
        tokens.append(token)
        if s < 5:
            prev[:, s+1] = token
    probes["draft_tokens"] = torch.stack(tokens, 1)
    return probes


@torch.inference_mode()
def verify(args):
    torch.set_num_threads(6)
    os.environ["ANGELSPEC_MTP_MOE_REFERENCE"] = "1"
    target = target_weights(args.target)
    model = upstream_model(args.source, Weights.draft(args.model), target)
    failed = False
    for batch, length in E2E_CASES:
        folder = args.fixtures / f"B{batch}_L{length}"
        cell = load_fixture(folder)
        result = predictions(model, target, cell)
        for key, val in result.items():
            expected = cell[key]
            if key == "draft_tokens":
                correct = (val == expected).sum().item()
                print(f"{folder.name} top1={correct}/{val.numel()}", flush=True)
                failed |= correct != val.numel()
            else:
                x, y = val.double().flatten(), expected.double().flatten()
                err, cos = (x-y).abs().max().item(), F.cosine_similarity(x, y, dim=0).item()
                print(f"{folder.name} {key} max_abs={err:.9g} cosine={cos:.12f}")
                failed |= err != 0.0 or not torch.isfinite(val).all().item()
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--target", type=Path, default=TARGET)
    parser.add_argument("--fixtures", type=Path, default=SCRATCH / "fixtures/dfly2_e2e_fixture")
    raise SystemExit(int(verify(parser.parse_args())))
