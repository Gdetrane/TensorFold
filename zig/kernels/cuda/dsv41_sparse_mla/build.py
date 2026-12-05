"""Build and audit the native sparse MLA fatbin, optionally build the local GPU harness."""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
SYMBOL = "dsv41_sparse_mla_pf"
NVCC = Path(os.environ.get("NVCC", "/opt/cuda/bin/nvcc"))
DUMP = NVCC.with_name("cuobjdump")


def capture(command, log):
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log.write_text(result.stdout)
    if result.returncode:
        raise SystemExit(result.stdout)
    return result.stdout


def require(condition, reason):
    if not condition:
        raise SystemExit("Failed audit: " + reason)


def instructions(sass):
    return re.findall(r"^\s*/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]*)", sass, re.M)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/r30-9-mla"))
    parser.add_argument("--baseline", type=Path, help="pinned 512-pick _sparse_attn_part cubin")
    parser.add_argument("--local", action="store_true", help="also build sm_75 image and driver harness")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    flags = [NVCC, "-O3", "-std=c++17"]
    image = out / (SYMBOL + ".fatbin")
    ptxas = capture(flags + ["-arch=sm_121", "--fatbin", "--ptxas-options=-v",
                             HERE / "prefill.cu", "-o", image], out / "ptxas.log")
    resources = capture([DUMP, "--dump-resource-usage", image], out / "resources.txt")
    sass = capture([DUMP, "--dump-sass", image], out / "kernel.sass")
    require("arch = sm_121" in resources and "Function " + SYMBOL + ":" in resources, "shipping symbol")
    require("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in ptxas, "stack/spills")
    m = re.search(r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", resources)
    require(m, "resource metadata")
    regs, stack, total_shared, local = map(int, m.groups())
    static = int(re.search(r"(\d+) bytes smem", ptxas)[1])
    require(stack == local == 0 and regs <= 128 and static <= 48 * 1024, "resource budgets")
    ops = instructions(sass)
    counts = Counter(op.split(".")[0] for op in ops)
    forbidden = re.compile(r"^(?:LDL|STL|DADD|DMUL|DFMA|DCHK|DMNMX|DSET|DSETP|D2[FDI]|[FI]2D|DMMA)\b"
                           r"|(?:\.F64|\.RCP64H|\.RSQ64H)\b")
    require(not any(forbidden.search(op) for op in ops), "local memory or FP64 SASS")
    require("HMMA.16816.F32.BF16" in ops and any(op.startswith("LDG") and ".128" in op for op in ops),
            "BF16 tensor core and 128-bit global load")
    # Allocation granularity is 256 registers per warp. cuobjdump includes CUDA's 1 KiB CTA reserve.
    ctas = min(65536 // (8 * ((32 * regs + 255) // 256) * 256), 102400 // total_shared, 48 // 8)
    require(ctas >= 2, "resident CTAs/SM")
    print(f"{image} sha256={hashlib.sha256(image.read_bytes()).hexdigest()}")
    print(f"regs={regs} static={static} shared_with_reserve={total_shared} local={local} stack={stack} "
          f"GB10_ctas={ctas} warps={8*ctas} instructions={len(ops)} HMMA={counts['HMMA']}")
    if args.baseline:
        old = instructions(capture([DUMP, "--dump-sass", args.baseline], out / "baseline.sass"))
        require("_sparse_attn_part" in (out / "baseline.sass").read_text() and old, "AOT baseline")
        prior = Counter(op.split(".")[0] for op in old)
        print(f"AOT instructions={len(old)} HMMA={prior['HMMA']} LDL={prior['LDL']} STL={prior['STL']} "
              f"candidate instruction delta={len(ops)-len(old):+d}")
    if args.local:
        capture(flags + ["-arch=sm_75", "--fatbin", "--ptxas-options=-v",
                         HERE / "prefill.cu", "-o", out / "mla75.fatbin"], out / "ptxas75.log")
        subprocess.run(flags + ["-arch=sm_75", "-Xcompiler=-march=native", HERE / "check.cu",
                                "-lcuda", "-o", out / "check"], check=True)


if __name__ == "__main__":
    main()
