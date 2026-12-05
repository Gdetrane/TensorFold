"""Publish the best already-rounded Markov table as a one-tensor TensorFold override."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from markov import HEAD, SHAPE, file_digest, tensor_digest


def verified(path, sha, shape=SHAPE):
    if file_digest(path) != sha:
        raise ValueError("file SHA-256 mismatch")
    with safe_open(path, framework="pt", device="cpu") as f:
        if f.keys() != [HEAD]:
            raise ValueError("unexpected override keys")
        head = f.get_tensor(HEAD)
        meta = json.loads((f.metadata() or {}).get("calibration", "{}"))
        if head.dtype != torch.float16 or tuple(head.shape) != shape or not head.isfinite().all():
            raise ValueError("invalid native FP16 weight")
        if meta.get("format") != "dspark-t2-override-v1" or meta.get("payload_sha256") != tensor_digest(head):
            raise ValueError("tensor SHA-256 mismatch")
        return head


def export(source, output, shape=SHAPE):
    if output.exists():
        raise FileExistsError(output)
    with safe_open(source, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if f.keys() != ["merged"] or meta.get("format") != "dspark-t2-fit-v1":
            raise ValueError("expected a fitted calibration checkpoint")
        head = f.get_tensor("merged")
        if meta["payload_sha256"] != tensor_digest(head):
            raise ValueError("fitted payload SHA-256 mismatch")
        with NamedTemporaryFile(dir=output.parent, suffix=".safetensors", delete=False) as t:
            tmp = Path(t.name)
        try:
            # A single, ordered provenance record also makes repeated exports byte-identical.
            record = json.dumps({**meta, "format": "dspark-t2-override-v1"}, sort_keys=True, separators=(",", ":"))
            save_file({HEAD: head}, tmp, metadata={"calibration": record})
            sha = file_digest(tmp)
            if not torch.equal(head, verified(tmp, sha, shape)):
                raise ValueError("export changed the rounded weight")
            tmp.replace(output)
        finally:
            tmp.unlink(missing_ok=True)
    return sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    write = sub.add_parser("export")
    write.add_argument("checkpoint", type=Path)
    write.add_argument("output", type=Path)
    check = sub.add_parser("verify")
    check.add_argument("file", type=Path)
    check.add_argument("--sha256", required=True)
    args = p.parse_args()
    if args.action == "export":
        print(f"{export(args.checkpoint, args.output)}  {args.output}")
    else:
        verified(args.file, args.sha256)
        print(f"{args.sha256}  {args.file} OK")


if __name__ == "__main__":
    main()
