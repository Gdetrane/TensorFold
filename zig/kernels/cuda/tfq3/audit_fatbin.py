"""Audit one architecture's nvcc -Xptxas=-v log and cuobjdump --dump-sass output."""

import argparse
import csv
from collections import Counter
import re
import sys
from pathlib import Path


def machine_code(sass):
    """Both 64-bit words of every SASS instruction, including scheduling controls."""
    sections = re.split(r"^\s*Function : (\S+)\s*$", sass, flags=re.MULTILINE)
    return {name: re.findall(r"/\* (0x[0-9a-f]{16}) \*/", body)
            for name, body in zip(sections[1::2], sections[2::2], strict=True)}


def elf_arches(dump):
    return re.findall(r"Fatbin elf code:\s+=+\s+arch = (sm_\w+)", dump)


def check_resources(path, names, targets):
    dump = path.read_text()
    if elf_arches(dump) != targets:
        sys.exit("resource-usage and SASS targets differ")
    sections = re.findall(r"^[ \t]*Function (\S+):\n([^\n]+)", dump, re.MULTILINE)
    if len(sections) != len(names) or {name for name, _ in sections} != names:
        sys.exit("incomplete or inconsistent resource-usage entry sets")
    for name, line in sections:
        if not all(re.search(rf"\b{resource}:0\b", line) for resource in ("LOCAL", "STACK")):
            sys.exit(f"nonzero or missing LOCAL/STACK for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ptxas", type=Path)
    parser.add_argument("sass", type=Path)
    parser.add_argument("--resources", type=Path, help="verify cuobjdump --dump-resource-usage LOCAL/STACK")
    parser.add_argument("--baseline-sass", type=Path, help="require identical machine code for every baseline export")
    args = parser.parse_args()
    log = args.ptxas.read_text()
    entries = re.findall(r"Compiling entry function '([^']+)' for '([^']+)'", log)
    props = re.findall(
        r"Function properties for (\S+)\s+(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads"
        r"\s+ptxas info\s+: Used (\d+) registers([^\n]*)", log
    )
    resources = {name: (int(stack), int(stores), int(loads), int(regs), extra)
                 for name, stack, stores, loads, regs, extra in props}
    ops = {}
    kernel = None
    sass = args.sass.read_text()
    elf_targets = elf_arches(sass)
    if len(elf_targets) != 1 or {arch for _, arch in entries} != set(elf_targets):
        sys.exit("expected one matching ptxas and SASS target")
    for line in sass.splitlines():
        if m := re.match(r"\s*Function : (\S+)", line):
            kernel = m[1]
            if kernel in ops:
                sys.exit(f"duplicate SASS entry {kernel}, audit one architecture at a time")
            ops[kernel] = Counter()
        elif kernel and (m := re.match(r"\s*/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]*)", line)):
            ops[kernel][m[1]] += 1
    names = {name for name, _ in entries}
    if not names or names != resources.keys() or names != ops.keys() or len(entries) != len(names):
        sys.exit("incomplete or inconsistent ptxas/SASS entry sets")
    if args.resources:
        check_resources(args.resources, names, elf_targets)
    if args.baseline_sass:
        baseline = args.baseline_sass.read_text()
        if elf_arches(baseline) != elf_targets:
            sys.exit("baseline and candidate SASS targets differ")
        before, after = machine_code(baseline), machine_code(sass)
        if not before:
            sys.exit("empty baseline")
        for name, words in before.items():
            if not words or words != after.get(name) or len(words) != 2 * ops[name].total():
                sys.exit(f"changed, missing or incomplete baseline machine code for {name}")
        print(f"{len(before)} baseline exports have identical machine code", file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["kernel", "arch", "regs", "static_smem", "stack", "spill_store", "spill_load",
                     "LDL", "STL", "FP64", "HMMA", "LDG", "MEMBAR", "WARPSYNC", "instructions",
                     "LDG_128", "LDG_64", "LDS", "SHFL", "BAR"])
    failed = []
    for name, arch in sorted(entries):
        counts = ops[name]
        stack, stores, loads, regs, extra = resources[name]
        smem = re.search(r"(\d+) bytes smem", extra)
        families = Counter()
        for opcode, n in counts.items():
            families[opcode.split(".")[0]] += n
        fp64 = sum(n for k, n in counts.items()
                   if ".F64" in k or re.match(r"^(D(ADD|MUL|FMA|SET|MNMX|RCP|SQRT|MMA|2)|[IF]2D)", k))
        local_load, local_store = families["LDL"], families["STL"]
        if not counts or any([stack, stores, loads, local_load, local_store, fp64]):
            failed.append(name)
        writer.writerow([name, arch, regs, int(smem[1]) if smem else 0, stack, stores, loads,
                         local_load, local_store, fp64, families["HMMA"], families["LDG"],
                         families["MEMBAR"], families["WARPSYNC"], counts.total(),
                         *(sum(n for op, n in counts.items() if op.startswith("LDG.") and width in op.split("."))
                           for width in ("128", "64")), families["LDS"], families["SHFL"], families["BAR"]])
    if failed:
        sys.exit("failed audit: " + ", ".join(failed))


if __name__ == "__main__":
    main()
