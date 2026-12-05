"""Audit encoded GB10 instructions, ptxas diagnostics and CTA resource ceilings."""
import re
import sys
from pathlib import Path


def functions(path):
    header, *parts = path.read_text().split("Function : ")
    if "arch = sm_121" not in header:
        raise ValueError(f"{path} is not an sm_121 disassembly")
    return dict(p.split("\n", 1) for p in parts)


def instructions(body):
    return [(int(pc, 16), op.strip()) for pc, op in re.findall(
        r"/\*([0-9a-f]+)\*/\s+([^;]*?);\s+/\* 0x", body)]


def k_loop(ops):
    # The innermost backward branch enclosing a tensor-core instruction.
    loops = []
    for end, op in ops:
        target = re.search(r"\bBRA(?:\.U)?\s+.*?(0x[0-9a-f]+)$", op)
        if target and int(target[1], 16) < end:
            loop = [o for pc, o in ops if int(target[1], 16) <= pc <= end]
            if any("HMMA." in o for o in loop):
                loops.append(loop)
    if not loops:
        raise ValueError("missing MMA weight loop")
    return min(loops, key=len)


def main():
    old, new, resources, ptxas = map(Path, sys.argv[1:])
    baseline, candidate = functions(old), functions(new)
    added = {f"small{b}_{k}_{w}" for b in (1, 2, 3) for k in (10, 12, 16) for w in (4, 8)}
    if len(baseline) != 92 or set(candidate) != set(baseline) | added:
        raise ValueError("unexpected entry points")
    words = re.compile(r"/\* (0x[0-9a-f]{16}) \*/")
    for name, body in baseline.items():
        enc = words.findall(body)
        if not enc or enc != words.findall(candidate[name]):
            raise ValueError(f"{name}: encoded SASS differs")
    text = ptxas.read_text()
    frames = re.findall(r"Function properties for (\w+)\s+(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", text)
    if {r[0] for r in frames} != set(candidate) or any(any(map(int, r[1:])) for r in frames):
        raise ValueError("missing ptxas entry, stack or spills")
    res = {n: tuple(map(int, fs)) for n, *fs in re.findall(
        r"Function (\w+):\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", resources.read_text())}
    if set(res) != set(candidate):
        raise ValueError("missing resource record")
    print("export,regs,static_bytes,rows,threads,dynamic_bytes,CTAs_per_SM,loop_slots,HMMA,LDG128,IDP4A,HFMA2,SHF")
    for name, body in candidate.items():
        regs, stack, static, local = res[name]
        ops = instructions(body)
        if not ops or stack or local or any(re.search(r"\b(?:LDL|STL|DADD|DMUL|DFMA|DSET\w*|DMNMX|DCHK|DMMA|F64|RCP64H|RSQ64H)\b", o) for _, o in ops):
            raise ValueError(f"{name}: local, stack, or double instruction")
        if name in added and ("ACQBULK" not in body or "PREEXIT" not in body):
            raise ValueError(f"{name}: missing PDL wait or dependent launch")
        family, *fields = name.split("_")
        if family not in ("lanes", "lanes2", "small1", "small2", "small3") or int(fields[0]) not in (10, 12, 16):
            continue
        wk = int(fields[1])
        folded = family == "small3" and wk == 8
        physical = 4 if folded else wk
        loop = k_loop(ops)
        counts = [sum(key in op for op in loop) for key in ("HMMA.", "LDG.E.128", "IDP.4A", "HFMA2", "SHF.")]
        for rows in {"lanes": (1,6,12,16), "lanes2": (24,), "small1": (1,6), "small2": (12,16), "small3": (24,)}[family]:
            dynamic = (physical * min(rows, 8) + (rows if folded else 0)) * 512
            # 256-register warp allocation and 256-byte shared allocation granules.
            reg_ctas = 65536 // (((regs * 32 + 255) // 256 * 256) * physical)
            smem_ctas = 102400 // ((static + dynamic + 255) // 256 * 256)
            ctas = min(reg_ctas, smem_ctas, 48 // physical)
            if name in added and (ctas < 2 or not counts[1]):
                raise ValueError(f"{name}: insufficient occupancy or no vector weight loads")
            print(name, regs, static, rows, physical * 32, dynamic, ctas, len(loop), *counts, sep=",")
    print(f"PASS: {len(baseline)} identical original exports, {len(candidate)} clean sm_121 exports", file=sys.stderr)


if __name__ == "__main__":
    main()
