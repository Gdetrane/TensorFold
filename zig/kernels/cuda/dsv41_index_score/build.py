"""Build/audit the shipping image. --local also builds the Turing image and driver harness."""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
SYMBOL = "dsv41_index_score"
NVCC = Path(os.environ.get("NVCC", "/opt/cuda/bin/nvcc"))
DUMP = NVCC.with_name("cuobjdump")


def capture(cmd, log):
    r = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log.write_text(r.stdout)
    if r.returncode:
        raise SystemExit(r.stdout)
    return r.stdout


def require(test, reason):
    if not test:
        raise SystemExit(f"audit failed: {reason}")


def instructions(sass):
    return re.findall(r"^\s*/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]*)", sass, re.M)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/r30-10-idx"))
    parser.add_argument("--baseline", type=Path, help="pinned keyed _index_score_rows cubin")
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    flags = [NVCC, "-O3", "-std=c++17"]
    image = out / (SYMBOL + ".fatbin")
    ptxas = capture(flags + ["-arch=sm_121", "--fatbin", "--ptxas-options=-v", HERE / "score.cu", "-o", image],
                    out / "ptxas.log")
    resources = capture([DUMP, "--dump-resource-usage", image], out / "resources.txt")
    sass = capture([DUMP, "--dump-sass", image], out / "kernel.sass")
    require("arch = sm_121" in resources and "Function " + SYMBOL + ":" in resources, "shipping entry point")
    require("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in ptxas, "stack/spills")
    m = re.search(r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", resources)
    require(m, "resource metadata")
    regs, stack, shared, local = map(int, m.groups())
    require(regs <= 128 and stack == local == 0, "registers/stack/local")
    ops = instructions(sass)
    banned = re.compile(r"^(?:LDL|STL|DADD|DMUL|DFMA|DCHK|DMNMX|DSET|DSETP|D2[FDI]|[FI]2D|DMMA)\b"
                        r"|(?:\.F64|\.RCP64H|\.RSQ64H)\b")
    require(not any(banned.search(op) for op in ops), "local memory or FP64 SASS")
    hmma = ops.count("HMMA.16816.F32.BF16")
    require(hmma and any(op.startswith("LDSM") for op in ops), "BF16 tensor core / matrix load")
    # Registers are allocated in 256-register warp quanta. cuobjdump includes CUDA's 1 KiB reserve.
    ctas = min(65536 // (8 * ((32 * regs + 255) // 256) * 256), 102400 // shared, 48 // 8)
    require(ctas >= 2, "resident CTAs/SM")
    print(f"{image} sha256={hashlib.sha256(image.read_bytes()).hexdigest()}")
    print(f"regs={regs} shared_with_reserve={shared} local={local} stack={stack} CTAs={ctas} warps={8*ctas} "
          f"SASS={len(ops)} HMMA={hmma}")
    if args.baseline:
        old = capture([DUMP, "--dump-sass", args.baseline], out / "baseline.sass")
        require("Function : _index_score_rows" in old, "wrong AOT kernel")
        counts = Counter(op.split(".")[0] for op in instructions(old))
        print(f"AOT SASS={counts.total()} HMMA={counts['HMMA']} LDL={counts['LDL']} STL={counts['STL']} "
              f"static SASS delta={len(ops)-counts.total():+d}")
    if args.local:
        capture(flags + ["-arch=sm_75", "--fatbin", "--ptxas-options=-v", HERE / "score.cu",
                         "-o", out / "score75.fatbin"], out / "ptxas75.log")
        subprocess.run(flags + ["-arch=sm_75", "-Xcompiler=-ffp-contract=off", HERE / "check.cu",
                                "-lcuda", "-o", out / "check"], check=True)


if __name__ == "__main__":
    main()
