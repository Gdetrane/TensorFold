"""Compile r24's Triton baseline for the standalone CUDA test. No GPU or weights required.

uv run --no-project --python <reference-env>/bin/python python reference.py /path/to/cuda/kernels.py build/mhc/ref
"""

import argparse
import importlib.util
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arch", type=int, default=75)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("r24_kernels", args.source)
    kernels = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = kernels
    spec.loader.exec_module(kernels)
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = []

    def emit(name, warps, key=None, **constants):
        fn = getattr(kernels, name)
        sig = {}
        for arg in fn.arg_names:
            if arg in constants:
                sig[arg] = "constexpr"
            elif arg in ("rows", "RS", "os_"):
                sig[arg] = "i32"
            elif arg in ("eps", "hc_eps"):
                sig[arg] = "fp32"
            elif arg in ("X", "XO", "H", "XOUT", "OUT", "NW", "S0", "S1", "S2", "S3",
                         "H0", "H1", "H2", "H3") or (arg == "G" and constants.get("POSTED") is False):
                sig[arg] = "*bf16"
            else:
                sig[arg] = "*fp32"
        attrs = {(i,): [["tt.divisibility", 16]] for i, (arg, ty) in enumerate(sig.items())
                 if ty.startswith("*") or arg in ("RS", "os_")}
        module = compile(ASTSource(fn, sig, constants, attrs), target=GPUTarget("cuda", args.arch, 32),
                         options={"num_warps": warps})
        filename = key or name
        (args.out / (filename + ".cubin")).write_bytes(module.asm["cubin"])
        manifest.append(f"{filename} {name} {warps * 32} {module.metadata.shared}\n")

    shape = {"WIDE": 20480, "D": 5120, "NB": 40, "SUB": 128, "MB": 8}
    for rb in (1, 2, 3, 4, 8):
        emit("_hc_mix_part", 2, f"mix{rb}", **shape, WORLD=1, POSTED=False, RB=rb, PDL=False, XPF=False)
    emit("_hc_mix_pf", 2, **shape, WORLD=2, POSTED=True, RB=8)
    emit("_hc_partial", 2, WIDE=20480, NB=40, SUB=128)
    finish = {"D": 5120, "NB": 40, "ITERS": 20}
    emit("_hc_finish", 8, **finish, BLOCK=1024)
    emit("_hc_finish_s", 8, **finish, BLOCK=1024, NROT=0, RSPLIT=1, PDL=False, SINK=False)
    emit("_hc_sinkhorn", 8, **finish)
    emit("_hc_post_only", 2, WIDE=20480, D=5120, KB=512, WORLD=2, PDL=False)
    emit("_hc_post", 4, D=5120, WORLD=2, BLOCK=1024, PDL=False)
    emit("_tap", 4, D=5120, BLOCK=1024, PDL=False)
    (args.out / "manifest").write_text("".join(manifest))


if __name__ == "__main__":
    main()
