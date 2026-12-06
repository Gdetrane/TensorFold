"""Build the standalone RTX comparison with the served EXL3 CUDA sources.

uv run --no-project -p 3.12 check_x3pf.py FORK/src/tensorfold/cuda/exl3 OUT_DIR [V1.fatbin V2.fatbin]
Append --prompt-moe IMAGE [X3PF_IMAGE] for the independent rotation and gate/up ablations.
Use --r31 PROMPT_R31 X3PF_V2 [--check-only] [ROWS ...] for both EXL3 group sizes.
"""
import subprocess
import sys
from pathlib import Path


def main(reference, output, *images):
    if images[:1] == ("--r31",):
        if len(images) < 3:
            raise ValueError("--r31 needs the combined and x3pf_v2 sm_75 images, then optional row counts")
    elif images[:1] == ("--prompt-moe",):
        if len(images) not in (2, 3):
            raise ValueError("--prompt-moe requires IMAGE and optionally a reference X3PF_IMAGE")
    elif len(images) not in (0, 2):
        raise ValueError("pass both v1 and v2 fatbins for paired timing")
    here = Path(__file__).resolve().parent
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    reference = Path(reference)
    # Keep the original grouping, codebook, reductions, rotation, epilogues and combine.
    # Only the Ampere ISA primitives need equivalents on sm_75. Omit the Torch host API.
    grouped = (reference / "experts_grouped.cuh").read_text()
    grouped = grouped[grouped.index("namespace tf_exl3x {"):grouped.index("// Prompt chunks with each warp decoding")]
    start = grouped.index('    asm volatile("mma.sync.aligned.m16n8k16')
    grouped = grouped[:start] + "    qmm_frag::mma_f16_v(d, a, b);\n" + grouped[grouped.index("\n}", start):]
    start = grouped.index("    const unsigned s = (unsigned)__cvta_generic_to_shared(smem)")
    end = grouped.index("__device__ __forceinline__ void ldmatrix_x4", start)
    grouped = grouped[:start] + """    tf_common::cp16z(smem, gmem, ok);
}
__device__ __forceinline__ void cp_async_commit() { tf_common::cp_commit(); }
template <int N> __device__ __forceinline__ void cp_async_wait() { tf_common::cp_wait<N>(); }
""" + grouped[end:]
    base = (reference / "experts.cu").read_text()
    base = base[base.index("namespace {"):base.index("// out[r][d] = the sum over slots")]
    (output / "served.cuh").write_text(grouped.replace("namespace tf_exl3x", "namespace served") + "}\n" + base + "}\n")
    binary = output / "check_x3pf"
    subprocess.run(["nvcc", "-O3", "-std=c++17", "-arch=sm_75", "-I", str(output),
                    str(here / "check_x3pf.cu"), "-o", str(binary)], check=True)
    subprocess.run([binary, *images], check=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
