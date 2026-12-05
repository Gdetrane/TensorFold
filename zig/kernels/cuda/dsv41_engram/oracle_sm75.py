"""Prepare the pinned kit gate and its AOT manifest for parity on Turing."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


def scalar_pair(match):
    op, dest, operands = match.groups()
    src = [s.strip() for s in operands.split(",")]
    code = ["{", ".reg .b32 a<6>, y<2>;"]
    for i, reg in enumerate(src):
        code.append(f"mov.b64 {{a{2*i}, a{2*i+1}}}, {reg};")
    for j in range(2):
        args = ", ".join(f"a{2*i+j}" for i in range(len(src)))
        code.append(f"{op}.f32 y{j}, {args};")
    code.append(f"mov.b64 {dest}, {{y0, y1}}; }}")
    return "\n".join(code)


def pack_bf16(match):
    dest, hi, lo = match.groups()
    # Turing lacks CVT.RN.BF16x2. RNE each FP32 word, including NaN canonicalization.
    code = ["{ .reg .b32 a,b,t; .reg .pred p;"]
    for reg, src in (("a", hi), ("b", lo)):
        code += [f"setp.nan.f32 p, {src}, {src};", f"bfe.u32 t, {src}, 16, 1;",
                 f"add.u32 {reg}, {src}, 32767;", f"add.u32 {reg}, {reg}, t;",
                 f"selp.b32 {reg}, 0x7fff0000, {reg}, p;"]
    return "\n".join(code + [f"prmt.b32 {dest}, b, a, 0x7632; }}"])


source_hash = "47366e548750913b619a29a6b7e5578409e3766ebe5dde788382e1c566033505"


def main():
    source, manifest, output = map(Path, sys.argv[1:])
    if hashlib.sha256(source.read_bytes()).hexdigest() != "2bd36d46636acce81e11c0a482f3d3f555d882c23907c495966c556a38b3e3e5":
        raise ValueError("expected the pinned sm_121 _engram_gate cubin")
    dump = subprocess.check_output(["readelf", "-p", ".nv_debug_ptx_txt", source], text=True)
    lines = re.findall(r"^  \[ *[0-9a-f]+\]  (.*)$", dump, re.M)
    ptx = "\n".join(lines).replace("^I", "\t").split(".section")[0]
    ptx = ptx.replace(".target sm_121a", ".target sm_75")
    ptx = re.sub(r"griddepcontrol\.(wait|launch_dependents);", "", ptx)
    ptx = re.sub(r"(mul|add|fma\.rn)\.f32x2\s+(%rd\d+), (.*?);", scalar_pair, ptx)
    ptx = re.sub(r"cvt\.f32\.bf16\s+(%r\d+), (%rs\d+);", r"mov.b32 \1, {0, \2};", ptx)
    ptx = re.sub(r"cvt\.rn\.bf16x2\.f32\s+(%r\d+), (%r\d+), (%r\d+);", pack_bf16, ptx)
    (output / "oracle.ptx").write_text(ptx)
    entry, = (k for k in json.loads(manifest.read_text())["kernels"]
              if k["fn"] == "_engram_gate" and k["hash"] == source_hash)
    entry.update(hash="oracle", pdl=False)
    entry["consts"]["PDL"] = {"int": 0}
    (output / "aot.json").write_text(json.dumps({"kernels": [entry]}))


if __name__ == "__main__":
    main()
