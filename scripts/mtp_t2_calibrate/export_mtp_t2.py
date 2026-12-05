"""Export calibrated DSpark weights. For joint mode OUTPUT is TF_DS_MTP_ADAPTER
and --markov-output is TF_DS_MTP_OVERRIDE. Verify each file using its printed SHA-256.
"""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from markov import HEAD, SHAPE, file_digest, tensor_digest

DOWN = "mtp.adapter.down.weight"
UP = "mtp.adapter.up.weight"


def validate(tensors, meta, kind, shape, width):
    if kind == "markov":
        head = tensors[HEAD]
        if head.dtype != torch.float16 or tuple(head.shape) != shape or not head.isfinite().all():
            raise ValueError("invalid native FP16 weight")
        pairs = ((HEAD, "payload_sha256"),)
    else:
        a, b = tensors[DOWN], tensors[UP]
        if (a.ndim != 2 or not 64 <= a.shape[0] <= 256 or a.shape[1] != width
                or b.shape != a.T.shape or any(t.dtype != torch.float16 or not t.isfinite().all() for t in (a, b))):
            raise ValueError("invalid FP16 adapter weights")
        pairs = ((DOWN, "down_sha256"), (UP, "up_sha256"))
    if any(tensor_digest(tensors[name]) != meta.get(key) for name, key in pairs):
        raise ValueError("tensor SHA-256 mismatch")


def verified(path, sha, shape=SHAPE, width=5120):
    if file_digest(path) != sha:
        raise ValueError("file SHA-256 mismatch")
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        meta = json.loads((f.metadata() or {}).get("calibration", "{}"))
        if keys == {HEAD}:
            kind = "markov"
            if meta.get("format") != "dspark-t2-override-v1":
                raise ValueError("unexpected Markov format")
        elif keys == {DOWN, UP} and meta.get("format") == "dspark-t2-adapter-v1":
            kind = "adapter"
        else:
            raise ValueError("unexpected override keys or format")
        tensors = {k: f.get_tensor(k) for k in keys}
        validate(tensors, meta, kind, shape, width)
        return tensors[HEAD] if kind == "markov" else tensors


def export(source, output, shape=SHAPE, *, mode=None, markov_output=None, width=5120):
    with safe_open(source, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        fitted = meta.get("mode", "markov")
        keys = {"markov": {"merged"}, "adapter": {"up", "down"}, "joint": {"merged", "up", "down"}}
        if (fitted not in keys or set(f.keys()) != keys[fitted] or
                meta.get("format") != ("dspark-t2-fit-v1" if fitted == "markov" else "dspark-t2-fit-v2")):
            raise ValueError("expected a fitted calibration checkpoint")
        mode = mode or fitted
        if mode not in keys or not keys[mode] <= keys[fitted]:
            raise ValueError(f"{mode} weights absent from {fitted} checkpoint")
        if (mode == "joint") != (markov_output is not None):
            raise ValueError("joint export needs OUTPUT (adapter) and --markov-output")
        destinations = ([(output, "adapter"), (markov_output, "markov")] if mode == "joint" else [(output, mode)])
        if len({dest.resolve() for dest, _ in destinations}) != len(destinations):
            raise ValueError("exports require separate paths")
        staged, published = [], []
        try:
            for dest, kind in destinations:
                if dest.exists():
                    raise FileExistsError(dest)
                if kind == "markov":
                    tensors = {HEAD: f.get_tensor("merged")}
                    record = {**meta, "format": "dspark-t2-override-v1"}
                else:
                    tensors = {DOWN: f.get_tensor("down"), UP: f.get_tensor("up")}
                    record = {**meta, "format": "dspark-t2-adapter-v1"}
                header = {"calibration": json.dumps(record, sort_keys=True, separators=(",", ":"))}
                with NamedTemporaryFile(dir=dest.parent, delete=False) as t:
                    temp = Path(t.name)
                staged.append((temp, dest))
                save_file(tensors, temp, metadata=header)
                sha = file_digest(temp)
                verified(temp, sha, shape, width)
                published.append((dest, sha))
            linked = []
            try:
                for temp, dest in staged:
                    os.link(temp, dest)
                    linked.append(dest)
            except OSError:
                for dest in linked:
                    dest.unlink()
                raise
        finally:
            for temp, _ in staged:
                temp.unlink(missing_ok=True)
        return dict(published) if mode == "joint" else published[0][1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    write = sub.add_parser("export")
    write.add_argument("checkpoint", type=Path)
    write.add_argument("output", type=Path)
    write.add_argument("--mode", choices=("markov", "adapter", "joint"), help="defaults to fitted mode")
    write.add_argument("--markov-output", type=Path, help="second destination for joint export")
    check = sub.add_parser("verify")
    check.add_argument("file", type=Path)
    check.add_argument("--sha256", required=True)
    args = p.parse_args()
    if args.action == "export":
        result = export(args.checkpoint, args.output, mode=args.mode, markov_output=args.markov_output)
        for path, digest in (result if isinstance(result, dict) else {args.output: result}).items():
            print(f"{digest}  {path}")
    else:
        verified(args.file, args.sha256)
        print(f"{args.sha256}  {args.file} OK")


if __name__ == "__main__":
    main()
