"""Compare build.sh's sm_121 disassembly with the original TopK image."""

import re
import sys
from pathlib import Path


def functions(path):
    header, *parts = path.read_text().split("Function : ")
    if "arch = sm_121" not in header:
        raise ValueError(f"{path} is not an sm_121 disassembly")
    return dict(part.split("\n", 1) for part in parts)


def report_loop(name, body):
    # cuobjdump prints a byte PC, optional predicate, opcode/operands and encoding.
    instructions = {
        int(pc, 16): op.strip()
        for pc, op in re.findall(r"/\*([0-9a-f]+)\*/\s+([^;]*?);\s+/\* 0x", body)
    }
    for end, op in instructions.items():
        branch = re.search(r"\bBRA(?:\.U)?\s+[^;]*?(0x[0-9a-f]+)$", op)
        if branch is None:
            continue
        start = int(branch[1], 16)
        loop = [op for pc, op in instructions.items() if start <= pc <= end]
        hmma = sum("HMMA." in op for op in loop)
        if hmma and any("BAR.SYNC" in op for op in loop) and any("IDP.4A" in op for op in loop):
            print(f"{name} {start:#x}..{end:#x}  {len(loop)}/{hmma} = {len(loop)/hmma:.4f} slots/HMMA")
            return
    raise ValueError(f"{name}: no packed GEMM loop found")


def main():
    old, new = (functions(Path(path)) for path in sys.argv[1:])
    widths = (6, 8, 10, 12, 16)
    expected = {"dsv41_prefill_topk512"} | {
        f"dsv41_pfdense_{layout}k{w}" for layout in ("", "lanes_") for w in widths
    }
    added = {"dsv41_pfdense_v3_m64_k10", "dsv41_pfdense_v3_m128_k10"}
    if old.keys() != expected or new.keys() != expected | added:
        raise ValueError("unexpected baseline or candidate export set")
    for name in sorted(old):
        # Both 64-bit halves include instruction scheduling/control bits.
        enc = r"/\* (0x[0-9a-f]{16}) \*/"
        words = re.findall(enc, old[name])
        if not words or words != re.findall(enc, new[name]):
            raise ValueError(f"{name}: encoded SASS differs")
    print("11/11 original sm_121 exports have identical encoded SASS")
    for name in [f"dsv41_pfdense_lanes_k{w}" for w in widths] + sorted(added):
        report_loop(name, new[name])


if __name__ == "__main__":
    main()
