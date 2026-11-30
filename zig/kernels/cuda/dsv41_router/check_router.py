"""Check the standalone sm_75 router image against the served Triton source.

uv run --no-project --python TORCH_PYTHON python check_router.py IMAGE kernels.py [EAQ_SHARD]
"""
import ctypes as C
import importlib.util
import json
import statistics
import struct
import sys
import time

import torch


class Args(C.Structure):
    _fields_ = [(name, C.c_void_p) for name in ("x", "w", "bias", "pick", "wts", "logits", "count")] + [
        ("rows", C.c_int), ("shared_id", C.c_int), ("scale", C.c_float)]


def cuda(fn, *args):
    err = fn(*args)
    if err:
        raise RuntimeError(f"{fn.__name__} returned {err}")


def run(image, source, shard=None):
    spec = importlib.util.spec_from_file_location("ds_ref", source)
    ref = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ref
    spec.loader.exec_module(ref)
    ref.set_switch("pdl", False)
    torch.manual_seed(3481)
    torch.set_default_device("cuda")
    torch.cuda.init()
    torch.cuda.current_stream()
    drv = C.CDLL("libcuda.so.1")
    module = C.c_void_p()
    cuda(drv.cuModuleLoad, C.byref(module), image.encode())
    w = torch.randn(384, 5120, dtype=torch.float16) * 0.02
    bias = torch.randn(384, dtype=torch.float32) * 0.1
    if shard:
        with open(shard, "rb") as f:
            n, = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
            gate = next(k[:-6] for k in header if k.endswith(".ffn.gate.weight") and k[:-6] + "bias" in header)
            for target, suffix in ((w, "weight"), (bias, "bias")):
                name = gate + suffix
                t = header[name]
                start, end = t["data_offsets"]
                f.seek(8 + n + start)
                raw = torch.frombuffer(bytearray(f.read(end-start)), dtype={
                    "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[t["dtype"]])
                target.copy_(raw.view_as(target))
    for r in (1, 2, 4, 6, 8, 12, 16):
        func = C.c_void_p()
        tile = 1 << (r - 1).bit_length()
        cuda(drv.cuModuleGetFunction, C.byref(func), module, f"dsv41_router_r{tile}".encode())
        x = torch.randn(r, 5120, dtype=torch.bfloat16)
        pick = torch.empty((r, 7), dtype=torch.int32)
        wts = torch.empty_like(pick, dtype=torch.float32)
        pref, wref = torch.empty_like(pick), torch.empty_like(wts)
        lg = torch.empty((r, 384))
        cnt = torch.zeros(1, dtype=torch.int32)
        args = Args(*(t.data_ptr() for t in (x, w, bias, pick, wts, lg, cnt)), r, 384, 1.5)
        params = (C.c_void_p * 1)(C.addressof(args))
        parts = None

        def baseline():
            nonlocal parts
            parts = ref.rowmm_gate(x, w)
            ref.route(parts, bias, 6, 1.5, args.shared_id, pref, wref)

        baseline()
        graphs = []
        for variant in (0, 1):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                if variant:
                    cuda(drv.cuLaunchKernel, func, 384, 1, 1, 128, 1, 1, 0,
                         C.c_void_p(torch.cuda.current_stream().cuda_stream), params, None)
                else:
                    baseline()
            graphs.append(graph)
        # Replay the same captured pointers with new input, poisoned output and no counter reset.
        saved_bias = bias.clone()
        for case in range(5):
            if case == 4:
                x.zero_()
                bias.zero_()  # exact ties across the entire expert axis
            else:
                x.normal_().mul_((0.1, 1, 10, 100)[case])
            pick.fill_(-1)
            wts.fill_(float("nan"))
            lg.fill_(float("nan"))
            for graph in graphs:
                graph.replay()
            expected = torch.zeros_like(lg)
            for part in parts.unbind(1):
                expected += part
            for label, a, b in (("logit", lg, expected), ("pick", pick, pref), ("weight", wts, wref)):
                bad = a.view(torch.int32) != b.view(torch.int32)
                if bad.any():
                    raise ValueError(f"R={r} case={case} {label} mismatches={bad.sum().item()} "
                                     f"max_abs={(a-b).abs().max().item()} first={a[bad][0]}, {b[bad][0]}")
            assert cnt.item() == 0
        bias.copy_(saved_bias)
        x.normal_()
        warm_until = time.monotonic() + 0.3
        while time.monotonic() < warm_until:
            for _ in range(32):
                for graph in graphs:
                    graph.replay()
            torch.cuda.synchronize()
        times = [[], []]
        for pair in range(15):
            for i in ((0, 1) if pair % 2 == 0 else (1, 0)):
                start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                for _ in range(10):
                    graphs[i].replay()
                stop.record()
                stop.synchronize()
                times[i].append(start.elapsed_time(stop) * 100)
        print(f"R={r:2} logit/pick/weight bit mismatches=0 counter=0 "
              f"baseline_us={statistics.median(times[0]):.3f} fused_us={statistics.median(times[1]):.3f}", flush=True)
    cuda(drv.cuModuleUnload, module)


if __name__ == "__main__":
    run(*sys.argv[1:])
