"""Make the pinned GB10 score PTX executable on Turing for a differential test.

Keeps the original loads, fragment layout, MMA order, reductions and stores. Each
k16 becomes two k8 MMAs with FP16 operands. Use finite FP4 fixtures representable
in both formats. This is a local reference image, never a shipping kernel.
"""
import argparse
from pathlib import Path
import re
import struct
import subprocess


def embedded_ptx(cubin):
    data = cubin.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError("expected little-endian ELF64 cubin")
    shoff, = struct.unpack_from("<Q", data, 40)
    size, count, names = struct.unpack_from("<HHH", data, 58)

    def section(i):
        start = shoff + size * i
        name, = struct.unpack_from("<I", data, start)
        offset, length = struct.unpack_from("<QQ", data, start + 24)
        return name, data[offset:offset + length]

    _, strings = section(names)
    for i in range(count):
        name, body = section(i)
        if strings.startswith(b".nv_debug_ptx_txt\0", name):
            code = body.replace(b"\0", b"\n").split(b".section", 1)[0].decode()
            if ".entry _index_score_rows(" in code and ".target sm_121" in code:
                return code.strip()
    raise ValueError("missing _index_score_rows debug PTX")


def packed_fp32(match):
    op, dst, a, b = match.groups()
    return (f"{{ .reg .b32 a0,a1,b0,b1; mov.b64 {{a0,a1}},{a}; mov.b64 {{b0,b1}},{b}; "
            f"{op}.rn.f32 a0,a0,b0; {op}.rn.f32 a1,a1,b1; mov.b64 {dst},{{a0,a1}}; }}")


def store_matrix(match):
    # In x4, lanes [8*m,8*m+8) supply the eight row addresses of matrix m.
    # Lane l stores its adjacent element pair in row l/4 at byte 4*(l%4).
    base, offset, regs = match.groups()
    body = ["{ .reg .b32 lane,row,col,src,addr; mov.u32 lane,%laneid; shr.u32 row,lane,2; "
            "and.b32 col,lane,3; shl.b32 col,col,2;"]
    for i, reg in enumerate(regs.split(",")):
        body.append(f"add.u32 src,row,{i*8}; shfl.sync.idx.b32 addr,{base},src,31,-1; "
                    f"add.u32 addr,addr,col; st.shared.b32 [addr+{offset or 0}],{reg};")
    return " ".join(body + ["}"])


def mma(match):
    dst, a, b, acc = re.findall(r"\{([^}]+)\}", match[0])
    body = ["{ .reg .b32 x,y,v<6>; .reg .b16 h,j;"]
    for i, reg in enumerate((a + "," + b).split(",")):
        body.append(f"shl.b32 x,{reg},16; and.b32 y,{reg},0xffff0000; cvt.rn.f16.f32 h,x; "
                    f"cvt.rn.f16.f32 j,y; mov.b32 v{i},{{h,j}};")
    op = "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
    body.append(f"{op} {{{dst}}},{{v0,v1}},{{v4}},{{{acc}}}; {op} {{{dst}}},{{v2,v3}},{{v5}},{{{dst}}}; }}")
    return " ".join(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--out", type=Path, default=Path("build/r30-10-idx/pinned75.cubin"))
    parser.add_argument("--ptxas", default="/opt/cuda/bin/ptxas")
    args = parser.parse_args()
    src = re.sub(r"\.target sm_121a?\b", ".target sm_75", embedded_ptx(args.baseline))
    src = re.sub(r"(mul|add)\.f32x2\s+(%rd\d+), (%rd\d+), (%rd\d+);", packed_fp32, src)
    # E2M1 * power-of-two in the fixtures has zero low 16 mantissa bits.
    src = re.sub(r"cvt\.rn\.bf16x2\.f32\s+(%r\d+), (%r\d+), (%r\d+);", r"prmt.b32 \1,\3,\2,0x7632;", src)
    src = re.sub(r"cvt\.f32\.bf16\s+(%r\d+), (%rs\d+);", r"mov.b32 \1,{0,\2};", src)
    src = re.sub(r"stmatrix\.sync\.aligned\.m8n8\.x4\.shared\.b16 \[(%r\d+)(?:\+(\d+))?\], \{([^}]+)\};",
                 store_matrix, src)
    src, count = re.subn(r"mma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.bf16\.bf16\.f32[^;]+;", mma, src)
    if count != 128:
        raise ValueError(f"expected 128 pinned MMA sites, got {count}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ptx = args.out.with_suffix(".ptx")
    ptx.write_text(src + "\n")
    subprocess.run([args.ptxas, "-arch=sm_75", "-v", ptx, "-o", args.out], check=True)


if __name__ == "__main__":
    main()
