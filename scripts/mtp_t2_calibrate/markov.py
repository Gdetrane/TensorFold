"""DSpark's native Markov scorer and lossless FP16 checkpoint contract."""
import hashlib
from pathlib import Path

import torch
from safetensors import safe_open


HEAD = "mtp.2.markov_head.head.weight"
EMBED = "mtp.2.markov_head.embed.weight"
SHAPE = (129280, 256)


def file_digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tensor_digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def stock(path):
    path = Path(path)
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    found = {}
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as f:
            for name in {HEAD, EMBED}.intersection(f.keys()):
                if name in found:
                    raise ValueError(f"duplicate {name}")
                found[name] = f.get_tensor(name)
    for name, dtype in ((HEAD, torch.float16), (EMBED, torch.bfloat16)):
        if name not in found or found[name].shape != SHAPE or found[name].dtype != dtype:
            raise ValueError(f"expected {name} {dtype} {SHAPE}")
        if not found[name].isfinite().all():
            raise ValueError(f"nonfinite {name}")
    return found[HEAD], found[EMBED]


class _CudaBias(torch.autograd.Function):
    """Reuse the inference dot for the forward pass. Differentiate the rounded linear map with STE."""
    @staticmethod
    def forward(ctx, head, embedding, previous):
        from tensorfold.families.deepseek_v41.cuda import markov as mk

        ids = previous.contiguous().reshape(-1)
        vocab, width = head.shape
        # The whole-vocabulary tile order is the union of the two Zig ranks' ranges.
        # Each output is a single fixed-order dot. Each kernel takes up to NP rows.
        none = torch.full((vocab,), -1, device=head.device, dtype=torch.int32)
        out = torch.empty((ids.numel(), vocab), device=head.device, dtype=torch.float16)
        grid = ((vocab + mk.BN * mk.SUB - 1) // (mk.BN * mk.SUB), 1)
        for i in range(0, len(ids), mk.NP):
            mk._bias[grid](ids[i:], 1, none, embedding, head, out[i:], vocab,
                           min(mk.NP, len(ids) - i), vocab, 0, BN=mk.BN, SUB=mk.SUB,
                           RANK=width, NP=mk.NP, num_warps=4, **mk.K._pdl())
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(embedding[ids].half())
        return out.reshape(*previous.shape, vocab)

    @staticmethod
    def backward(ctx, grad):
        inputs, = ctx.saved_tensors
        g = grad.reshape(-1, grad.size(-1)).float()
        return (g.T @ inputs.float()).half(), None, None


def scores(base, previous, head, embedding):
    """Inference rounds the FP32 dot to FP16 before adding the FP32 base logits."""
    if head.is_cuda:
        bias = _CudaBias.apply(head, embedding, previous)
    else:
        bias = embedding[previous].half() @ head.T
    return base + bias.float()


def rollout(base, tokens, head, embedding):
    previous = tokens[..., 0]
    picks = []
    for row in base.unbind(-2):
        previous = scores(row, previous, head, embedding).argmax(-1)
        picks.append(previous)
    return torch.stack(picks, dim=-1)


class Correction(torch.nn.Module):
    """Low-rank correction in the 256-dimensional Markov feature space."""
    def __init__(self, head, rank):
        super().__init__()
        width = head.shape[1]
        if not 1 <= rank <= width:
            raise ValueError("adapter rank must be in [1, Markov width]")
        self.register_buffer("head", head)
        self.left = torch.nn.Parameter(torch.randn(width, rank, device=head.device) / width**0.5)
        self.right = torch.nn.Parameter(torch.zeros(rank, width, device=head.device))

    def merged(self):
        w = self.head.float()
        return (w + (w @ self.left) @ self.right).half()

    def forward(self, base, tokens, embedding):
        return scores(base, tokens[..., :-1], self.merged(), embedding)


def math_setup():
    # Prevent a host GPU's reduced-precision reduction from changing either fold or bias.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
