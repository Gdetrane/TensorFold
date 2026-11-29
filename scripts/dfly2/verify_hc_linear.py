"""Run tf_mxfp4_linear_kernel on the correction fixture with a native CUDA module."""
import argparse
import ctypes as C
from pathlib import Path

import torch
from dump_fixtures import SCRATCH, load_fixture


def verify(module_path, fixture):
    lib = C.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(lib, name)(*args)
        if status:
            raise RuntimeError(f"{name}: CUDA error {status}")

    call("cuInit", 0)
    ctx, module, kernel = C.c_void_p(), C.c_void_p(), C.c_void_p()
    call("cuDevicePrimaryCtxRetain", C.byref(ctx), 0)
    call("cuCtxSetCurrent", ctx)
    call("cuModuleLoad", C.byref(module), bytes(module_path))
    call("cuModuleGetFunction", C.byref(kernel), module, b"tf_mxfp4_linear_kernel")
    fx = load_fixture(fixture)
    for tag in ("out_f32", "out_bf16", "wh_out_f32", "we_out_f32"):
        x, c, s = (fx[key] for key in ("x", "codes", "scales"))
        if tag.startswith(("wh_", "we_")):
            half = int(tag.startswith("we_"))
            x, c, s = (t.chunk(2, 1)[half].contiguous() for t in (x, c, s))
        gold = fx[tag]
        out = torch.empty_like(gold)
        ptrs = []
        try:
            for t in (x, c, s, out):
                p = C.c_uint64()
                size = C.c_size_t(t.nbytes)
                call("cuMemAlloc_v2", C.byref(p), size)
                ptrs.append(p)
                if t is not out:
                    call("cuMemcpyHtoD_v2", p, C.c_void_p(t.data_ptr()), size)
            m, k = x.shape
            n = c.size(0)
            args = [*ptrs, C.c_int(k), C.c_int(n), C.c_int(out.dtype == torch.float32)]
            addresses = (C.c_void_p * len(args))(*(C.addressof(arg) for arg in args))
            call("cuLaunchKernel", kernel, (n+7)//8, m, 1, 256, 1, 1, k//32*68, None, addresses, None)
            call("cuMemcpyDtoH_v2", C.c_void_p(out.data_ptr()), ptrs[-1], C.c_size_t(out.nbytes))
        finally:
            for p in ptrs:
                call("cuMemFree_v2", p)
        error = (out.float() - gold.float()).abs().max().item()
        cosine = torch.nn.functional.cosine_similarity(out.flatten().double(), gold.flatten().double(), dim=0)
        matches = (out.argmax(-1) == gold.argmax(-1)).sum().item()
        print(f"{tag} max_abs={error:.10g} cosine={cosine:.15g} top1={matches}/{m}")
        torch.testing.assert_close(out, gold, atol=1e-4 if out.dtype == torch.float32 else 0, rtol=0)
        if matches != m:
            raise ValueError(f"{tag}: kernel and oracle choose different channels")
    call("cuModuleUnload", module)
    call("cuDevicePrimaryCtxRelease_v2", 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", type=Path, help="fatbin/cubin containing a native image for this GPU")
    parser.add_argument("--fixture", type=Path, default=SCRATCH / "fixtures/hc_linear_fixture")
    args = parser.parse_args()
    verify(args.module, args.fixture)
