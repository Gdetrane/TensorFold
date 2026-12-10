"""Run r37 v3 multi-stream (S=1..4) CUDA byte-layout, zero-sync tree builder, zero-copy indexer, and attention parity checks on sm_75."""
import argparse
import ctypes as ct
import math
import struct
import sys
from pathlib import Path

import torch

I = ct.c_int
F = ct.c_float
P = ct.c_void_p
D = "cuda"
MAX_STREAMS = 4


def check(err):
    if err:
        raise RuntimeError(f"CUDA driver error {err}")


class Driver:
    def __init__(self, path):
        torch.cuda.init()
        torch.empty(1, device=D)
        self.lib = ct.CDLL("libcuda.so.1")
        self.module = P()
        check(self.lib.cuModuleLoad(ct.byref(self.module), str(path.resolve()).encode()))

    def run(self, name, grid, block, *args):
        f = P()
        check(self.lib.cuModuleGetFunction(ct.byref(f), self.module, f"tf_tree_{name}".encode()))
        values = []
        for a in args:
            if isinstance(a, torch.Tensor):
                values.append(P(a.data_ptr()))
            elif isinstance(a, float):
                values.append(F(a))
            elif isinstance(a, int):
                values.append(I(a))
            else:
                values.append(a)
        pointers = (P * len(values))(*(ct.addressof(a) for a in values))
        check(self.lib.cuLaunchKernel(f, *grid, *block, 0, P(torch.cuda.current_stream().cuda_stream), pointers, None))


class CommitStream(ct.Structure):
    _fields_ = [
        ("q0", I),
        ("slot", I),
        ("base", I),
        ("end", I),
        ("n", I),
        ("tap_offset", I),
        ("path", I * 6),
    ]


class Commit(ct.Structure):
    _fields_ = [
        ("ring_rows", I),
        ("raw_rows", I),
        ("num_streams", I),
        ("pad", I),
        ("streams", CommitStream * MAX_STREAMS),
    ]


class PackedOut(ct.Structure):
    _fields_ = [
        ("len", ct.c_int32),
        ("pad", ct.c_int32),
        ("tokens", ct.c_uint32 * 16),
        ("p_draft", ct.c_float * 16),
        ("mask", ct.c_uint16 * 16),
        ("parents", ct.c_int8 * 16),
        ("depths", ct.c_uint8 * 16),
        ("ranks", ct.c_uint8 * 16),
    ]


assert ct.sizeof(CommitStream) == 48
assert ct.sizeof(Commit) == 208
assert ct.sizeof(PackedOut) == 216


def byte_data(rows, width):
    return torch.randint(0, 256, (rows, width), dtype=torch.uint8, device=D)


def decode_e2m1_e4m3(codes, scales):
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=D)
    vals = torch.cat((lut[(codes & 15).long()], lut[(codes >> 4).long()]), dim=-1)
    return (vals * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)).bfloat16()


def decode_e2m1_e8m0(codes, scales):
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=D)
    vals = torch.cat((lut[(codes & 15).long()], lut[(codes >> 4).long()]), dim=-1)
    sc = (scales.to(torch.int32) << 23).view(torch.float32).repeat_interleave(32, -1)
    return (vals * sc).bfloat16()


def key_to_f32(kv):
    hi = (kv >> 32) & 0xFFFFFFFF
    bits = hi if hi < 0x80000000 else (hi ^ 0x7FFFFFFF)
    return struct.unpack("f", struct.pack("I", bits))[0]


def ref_best_first(expand_fn, pending, tau, max_draft, max_branch, steps):
    """Exact Python reference of tree_spec.build (greedy best-first, insertion-order tie-break)."""
    tokens = [pending]
    parents = [-1]
    depths = [0]
    masks = [1]
    p_draft = [1.0]
    ranks = [0]
    queue = []
    parent = 0
    score = 1.0
    while len(tokens) <= max_draft:
        d = depths[parent]
        if d < steps:
            ids, probs = expand_fn(d, tokens[parent])
            ch = 4 if parent == 0 else max_branch
            for j in range(ch):
                queue.append((score * probs[j], parent, ids[j], probs[j], j))
        if not queue:
            break
        best = 0
        for j in range(1, len(queue)):
            if queue[j][0] > queue[best][0]:
                best = j
        v_score, v_par, v_tok, v_prob, v_rank = queue[best]
        if len(tokens) > 1 and v_score < tau:
            break
        queue.pop(best)
        r = len(tokens)
        tokens.append(v_tok)
        parents.append(v_par)
        depths.append(depths[v_par] + 1)
        masks.append(masks[v_par] | (1 << r))
        p_draft.append(v_prob)
        ranks.append(v_rank)
        parent = r
        score = v_score
    return tokens, parents, depths, masks, p_draft, ranks


def test_gpu_tree_builder(driver):
    """Verify multi-stream (S=1..4) zero-sync on-GPU batched tree builder against exact best-first reference."""
    cols = 64640
    vocab = 2 * cols
    n_tiles = (cols + 255) // 256
    rank_dim = 32
    block_n = 5
    torch.manual_seed(137)

    emb = torch.randn(vocab, rank_dim, device=D, dtype=torch.float16) * 0.25
    head = torch.randn(2, cols, rank_dim, device=D, dtype=torch.float16) * 0.25
    cached_ids = list(range(256))
    cached_ids[0] = 14
    cached_ids[14] = 0
    slot_table = torch.full((vocab,), -1, dtype=torch.int32, device=D)
    for idx, tok in enumerate(cached_ids):
        slot_table[tok] = idx
    cache = [(emb[cached_ids] @ head[rk].T).half() for rk in range(2)]

    # (num_streams, tau, max_draft, max_branch, steps, peak, pendings)
    configs = [
        (1, 0.15, 8, 3, 5, 12.0, [42]),
        (1, 0.12, 11, 3, 5, 10.0, [300]),
        (1, 0.50, 8, 3, 5, 4.0, [777]),
        (1, 0.05, 15, 4, 5, 6.0, [500]),
        (1, 0.25, 8, 3, 1, 8.0, [14]),
        (2, 0.15, 7, 3, 5, 11.0, [42, 301]),
        (2, 0.20, 5, 2, 5, 9.5, [14, 999]),
        (3, 0.15, 4, 3, 5, 10.5, [55, 600, 14]),
        (4, 0.15, 3, 2, 5, 10.0, [14, 42, 300, 888]),
        (4, 0.50, 3, 3, 5, 4.0, [701, 702, 703, 704]),
    ]

    worst_lse_err = 0.0
    for S, tau, max_draft, max_branch, steps, peak, pendings in configs:
        base = [torch.randn(S * block_n, cols, device=D, dtype=torch.float32) + 300.0 for _ in range(2)]
        for s in range(S):
            for lv in range(block_n):
                row = s * block_n + lv
                base[0][row, 37 + s * 11 + lv] = 300.0 + peak
                base[1][row, 37 + s * 11 + lv] = 300.0 + peak  # cross-rank tie!
                base[0][row, 200 + s * 13 + lv] = 300.0 + peak - 0.35
                base[1][row, 400 + s * 17 + lv] = 300.0 + peak - 0.85

        ts = steps + 1
        w_per_next = min(16 // S, max_draft + 1)
        w_tot_max = S * w_per_next
        assert w_tot_max <= 16
        work = torch.zeros(11200 // 4, dtype=torch.int32, device=D)
        dr_out = torch.zeros((S, ts), dtype=torch.int64, device=D)
        for s, p in enumerate(pendings):
            dr_out[s, 0] = p
        tree_outs_dev = torch.zeros((S * ct.sizeof(PackedOut)) // 4, dtype=torch.int32, device=D)
        partials = [torch.empty((w_tot_max * n_tiles, 12), dtype=torch.int32, device=D) for _ in range(2)]
        local = [torch.empty((w_tot_max, 12), dtype=torch.int32, device=D) for _ in range(2)]
        ranks_buf = torch.empty((2 * w_tot_max, 12), dtype=torch.int32, device=D)
        stage = [torch.empty((w_tot_max, cols), dtype=torch.float16, device=D) for _ in range(2)]

        driver.run("build_init", (S, 1, 1), (32, 1, 1), dr_out, work, ts, 14, w_per_next)

        for lv in range(steps):
            w_per_cur = 1 if lv == 0 else w_per_next
            w_tot_cur = S * w_per_cur
            batch_toks = work[: 2 * w_tot_cur].view(torch.int64)
            for rk in range(2):
                for gb in range(w_tot_cur):
                    tok_val = int(batch_toks[gb].item())
                    if int(slot_table[tok_val].item()) < 0:
                        stage[rk][gb] = (emb[tok_val] @ head[rk].T).half()
                driver.run(
                    "markov_tiles_batch",
                    (n_tiles, w_tot_cur, 1),
                    (256, 1, 1),
                    base[rk],
                    stage[rk],
                    cache[rk],
                    slot_table,
                    work,
                    lv,
                    block_n,
                    w_per_cur,
                    cols,
                    rk * cols,
                    partials[rk],
                    n_tiles,
                )
                driver.run("markov_rank_batch", (1, w_tot_cur, 1), (256, 1, 1), partials[rk], work, w_per_cur, n_tiles, local[rk])
            ranks_buf[:w_tot_cur].copy_(local[0][:w_tot_cur])
            ranks_buf[w_tot_cur : 2 * w_tot_cur].copy_(local[1][:w_tot_cur])
            if lv == 0:
                for s in range(S):
                    r0 = local[0][s].view(torch.float32).cpu()
                    r1 = local[1][s].view(torch.float32).cpu()
                    mmax = max(float(r0[8]), float(r1[8]))
                    mass = float(r0[9]) * math.exp(float(r0[8]) - mmax) + float(r1[9]) * math.exp(float(r1[8]) - mmax)
                    full_logits = torch.cat(
                        [base[rk][s * block_n] + (emb[pendings[s]] @ head[rk].T).half().float() for rk in range(2)]
                    ).double()
                    worst_lse_err = max(worst_lse_err, abs(mmax + math.log(mass) - float(torch.logsumexp(full_logits, 0))))

            driver.run(
                "build_step",
                (S, 1, 1),
                (32, 1, 1),
                ranks_buf,
                work,
                dr_out,
                tree_outs_dev,
                lv,
                ts,
                w_per_cur,
                w_per_next,
                w_tot_cur,
                float(tau),
                max_draft,
                max_branch,
                14,
                int(lv + 1 == steps),
            )

        torch.cuda.synchronize()
        raw_bytes = tree_outs_dev.cpu().numpy().tobytes()
        sz = ct.sizeof(PackedOut)

        for s in range(S):
            got = PackedOut.from_buffer_copy(raw_bytes[s * sz : (s + 1) * sz])
            cache_ref = {}

            def expand_ref(d, prev, s_idx=s):
                key = (d, prev)
                if key in cache_ref:
                    return cache_ref[key]
                row = s_idx * block_n + d
                logits = torch.cat([base[rk][row] + (emb[prev] @ head[rk].T).half().float() for rk in range(2)])
                lse = float(torch.logsumexp(logits.double(), 0))
                order = torch.argsort(logits, descending=True, stable=True)[:4]
                ids = order.cpu().tolist()
                probs = [math.exp(float(logits[i].item()) - lse) for i in ids]
                cache_ref[key] = (ids, probs)
                return ids, probs

            r_tok, r_par, r_dep, r_msk, r_p, r_rk = ref_best_first(expand_ref, pendings[s], tau, max_draft, max_branch, steps)
            assert got.len == len(r_tok), f"len mismatch S={S} s={s}: {got.len} vs {len(r_tok)}"
            for i in range(got.len):
                assert got.tokens[i] == r_tok[i], f"token[{i}] {got.tokens[i]} vs {r_tok[i]}"
                assert got.parents[i] == r_par[i], f"parent[{i}] {got.parents[i]} vs {r_par[i]}"
                assert got.depths[i] == r_dep[i], f"depth[{i}] {got.depths[i]} vs {r_dep[i]}"
                assert got.mask[i] == r_msk[i], f"mask[{i}] {got.mask[i]:#x} vs {r_msk[i]:#x}"
                assert got.ranks[i] == r_rk[i], f"rank[{i}] {got.ranks[i]} vs {r_rk[i]}"
                assert abs(got.p_draft[i] - r_p[i]) < 1e-5, f"p_draft[{i}] {got.p_draft[i]} vs {r_p[i]}"

            lin = [pendings[s]]
            for lv in range(steps):
                ids, _ = expand_ref(lv, lin[-1])
                lin.append(ids[0])
            assert dr_out[s].cpu().tolist() == lin, f"linear fallback mismatch S={S} s={s}: {dr_out[s].cpu().tolist()} vs {lin}"

    assert worst_lse_err < 1e-5
    return len(configs), worst_lse_err


def build_multi_meta(stream_specs, ring):
    """Build packed TreeRow[R], TreeLeaves, leaf_of[R], and per-row metadata for S=1..4 concurrent streams."""
    rows_list = []
    q0_arr = [0] * MAX_STREAMS
    sb_arr = [0] * MAX_STREAMS
    r0_arr = [0] * MAX_STREAMS
    ls_arr = [0] * MAX_STREAMS
    lc_arr = [0] * MAX_STREAMS
    leaf_masks = []
    leaf_depths = []
    leaf_of = []
    row_info = []  # (stream_idx, local_r, path_local, q0, slot, base, row0)

    row0 = 0
    for si, (parents, q0, slot, base) in enumerate(stream_specs):
        n = len(parents)
        paths = []
        for r, p in enumerate(parents):
            paths.append([r] if p < 0 else paths[p] + [r])
        has_child = [False] * n
        for r in range(1, n):
            if parents[r] >= 0:
                has_child[parents[r]] = True
        l0 = len(leaf_masks)
        for r in range(n):
            if not has_child[r]:
                leaf_masks.append(sum(1 << j for j in paths[r]))
                leaf_depths.append(len(paths[r]) - 1)
        lc = len(leaf_masks) - l0
        q0_arr[si] = q0
        sb_arr[si] = slot * ring
        r0_arr[si] = row0
        ls_arr[si] = l0
        lc_arr[si] = lc
        for r, path in enumerate(paths):
            bit = 1 << r
            assigned = next(l for l in range(l0, l0 + lc) if leaf_masks[l] & bit)
            leaf_of.append(assigned)
            pos_r = q0 + len(path) - 1
            mask_r = sum(1 << j for j in path)
            g_par = -1 if parents[r] < 0 else row0 + parents[r]
            rows_list.append([pos_r, mask_r, slot * ring, g_par, base, q0, row0, 0])
            row_info.append((si, r, path, q0, slot, base, row0))
        row0 += n

    assert row0 <= 16 and len(leaf_masks) <= 16
    leaves_buf = (
        [len(stream_specs), 0, 0, 0]
        + q0_arr
        + sb_arr
        + r0_arr
        + ls_arr
        + lc_arr
        + leaf_masks
        + [0] * (16 - len(leaf_masks))
        + leaf_depths
        + [0] * (16 - len(leaf_depths))
    )
    assert len(leaves_buf) == 56  # 224 bytes
    return (
        torch.tensor(rows_list, dtype=torch.int32, device=D),
        torch.tensor(leaves_buf, dtype=torch.int32, device=D),
        leaf_of,
        row_info,
    )


def test_zero_copy_indexer(driver, kernels):
    """Verify zero-copy live-history _index_score + tf_tree_index_tail* for S=1 and multi-stream S=2,4."""
    ih, idim, ring = 32, 128, 144
    p1 = [-1, 0, 0, 1, 2, 3, 1, 4, 5]
    p2 = [-1, 0, 0, 1, 2, 3]
    p3 = [-1, 0, 0, 1]

    worst_err = 0.0
    cases = [
        # (stream_specs[(parents, q0, slot, base)], ratio, nb, keys_mode, has_cand, dead_pad)
        ([(p1, 254, 1, 64)], 1, 1024, False, False, False),
        ([(p1, 255, 1, 64)], 2, 1024, False, False, False),
        ([(p1, 4094, 1, 64)], 1, 8192, True, True, True),
        ([(p1, 4096, 1, 64)], 1, 8192, True, False, True),
        ([(p1, 8191, 1, 64)], 2, 8192, True, True, True),
        ([(p1, 8192, 1, 64)], 2, 8192, True, False, True),
        # Multi-stream S=2 & S=4 with distinct q0s, slots, and bases!
        ([(p2, 254, 0, 64), (p2, 4095, 1, 192)], 1, 8192, True, True, True),
        ([(p2, 8191, 0, 64), (p2, 255, 2, 256)], 2, 8192, True, False, True),
        ([(p3, 127, 0, 64), (p3, 4094, 1, 192), (p3, 4096, 2, 320), (p3, 513, 3, 448)], 1, 8192, True, True, True),
        ([(p3, 255, 0, 64), (p3, 8191, 1, 256), (p3, 8192, 2, 512), (p3, 1024, 3, 768)], 2, 8192, False, False, False),
    ]
    for specs, ratio, nb, keys_mode, has_cand, dead_pad in cases:
        rows, _, _, row_info = build_multi_meta(specs, ring)
        R = len(row_info)
        pos = [q0 + len(path) - 1 for _, _, path, q0, _, _, _ in row_info]
        vis_vals = [(p + 1) // ratio for p in pos]
        hist_vis_vals = [q0 // ratio for _, _, _, q0, _, _, _ in row_info]
        bases = [base for _, _, _, _, _, base, _ in row_info]
        max_live = max(b // ratio + nb + 8 for b in bases)

        q = torch.randn((R, ih, idim), device=D).bfloat16()
        w = torch.randn((R, ih), device=D).bfloat16()
        live_c = byte_data(max_live, idim // 2)
        live_s = torch.randint(120, 132, (max_live, idim // 32), dtype=torch.uint8, device=D)
        tree_c = byte_data(R, idim // 2)
        tree_s = torch.randint(120, 132, (R, idim // 32), dtype=torch.uint8, device=D)
        live_bf16 = decode_e2m1_e8m0(live_c, live_s)
        tree_bf16 = decode_e2m1_e8m0(tree_c, tree_s)

        vis_t = torch.tensor(vis_vals, dtype=torch.int64, device=D)
        hist_vis_t = torch.tensor(hist_vis_vals, dtype=torch.int64, device=D)
        cbase = torch.tensor([b // ratio for b in bases], dtype=torch.int64, device=D)
        cb = 8
        cand = (torch.rand((R, nb // cb), device=D) > 0.2).to(torch.uint8) if has_cand else torch.empty(1, dtype=torch.uint8, device=D)
        nt = (nb + 63) // 64

        if not keys_mode:
            out_f32 = torch.empty((R, nb), dtype=torch.float32, device=D)
            kernels._index_score[(R, nt)](
                q, live_bf16, live_bf16, w, hist_vis_t, out_f32, nb, cbase, hist_vis_t, 0, out_f32, nt,
                IH=ih, ID=idim, BN=64, PACKED=False, HAS_BASE=True, PDL=False, HAS_CAND=False, CB=cb,
                KEYS=False, HAS_TMAX=False, SKIP_DEAD=True, DEAD_PAD=False,
            )
            driver.run(
                "index_tail", (R, 1, 1), (128, 1, 1),
                q, w, tree_c, tree_s, cand, nb // cb if has_cand else 0, cb, rows,
                out_f32, out_f32, out_f32, nb, nt, ratio, 0, 0, 0, 0, 0,
            )
            for r, (_, _, path, q0, _, base, row0) in enumerate(row_info):
                hv = hist_vis_vals[r]
                mat = live_bf16[base // ratio : base // ratio + nb].clone()
                for t in range(hv, vis_vals[r]):
                    end = (t + 1) * ratio - 1
                    mat[t] = tree_bf16[row0 + path[end - q0]]
                ref = torch.empty((1, nb), dtype=torch.float32, device=D)
                kernels._index_score[(1, nt)](
                    q[r : r + 1], mat, mat, w[r : r + 1], vis_t[r : r + 1], ref, nb,
                    torch.zeros(1, dtype=torch.int64, device=D), vis_t[r : r + 1], 0, ref, nt,
                    IH=ih, ID=idim, BN=64, PACKED=False, HAS_BASE=True, PDL=False, HAS_CAND=False, CB=cb,
                    KEYS=False, HAS_TMAX=False, SKIP_DEAD=True, DEAD_PAD=False,
                )
                assert torch.equal(out_f32[r, :hv], ref[0, :hv])
                assert torch.equal(out_f32[r, vis_vals[r] :], ref[0, vis_vals[r] :])
                if vis_vals[r] > hv:
                    diff = float((out_f32[r, hv : vis_vals[r]] - ref[0, hv : vis_vals[r]]).abs().max())
                    worst_err = max(worst_err, diff)
                    assert diff < 1e-3, f"index_tail f32 diff {diff}"
        else:
            out_keys = torch.full((R, nb), 0x1234567, dtype=torch.int64, device=D)
            tmax = torch.empty((R, nt), dtype=torch.int64, device=D)
            kernels._index_score[(R, nt)](
                q, live_bf16, live_bf16, w, hist_vis_t, out_keys, nb, cbase,
                cand if has_cand else hist_vis_t, nb // cb if has_cand else 0, tmax, nt,
                IH=ih, ID=idim, BN=64, PACKED=False, HAS_BASE=True, PDL=False, HAS_CAND=has_cand, CB=cb,
                KEYS=True, HAS_TMAX=True, SKIP_DEAD=True, DEAD_PAD=dead_pad,
            )
            driver.run(
                "index_tail", (R, 1, 1), (128, 1, 1),
                q, w, tree_c, tree_s, cand, nb // cb if has_cand else 0, cb, rows,
                out_keys, out_keys, tmax, nb, nt, ratio, 1, int(has_cand), 1, int(dead_pad), 0,
            )
            for r, (_, _, path, q0, _, base, row0) in enumerate(row_info):
                hv = hist_vis_vals[r]
                mat = live_bf16[base // ratio : base // ratio + nb].clone()
                for t in range(hv, vis_vals[r]):
                    end = (t + 1) * ratio - 1
                    mat[t] = tree_bf16[row0 + path[end - q0]]
                ref_k = torch.full((1, nb), 0x1234567, dtype=torch.int64, device=D)
                ref_tm = torch.empty((1, nt), dtype=torch.int64, device=D)
                kernels._index_score[(1, nt)](
                    q[r : r + 1], mat, mat, w[r : r + 1], vis_t[r : r + 1], ref_k, nb,
                    torch.zeros(1, dtype=torch.int64, device=D),
                    cand[r : r + 1] if has_cand else vis_t[r : r + 1], nb // cb if has_cand else 0, ref_tm, nt,
                    IH=ih, ID=idim, BN=64, PACKED=False, HAS_BASE=True, PDL=False, HAS_CAND=has_cand, CB=cb,
                    KEYS=True, HAS_TMAX=True, SKIP_DEAD=True, DEAD_PAD=dead_pad,
                )
                b_end = (vis_vals[r] + 63) // 64
                assert torch.equal(out_keys[r, :hv], ref_k[0, :hv])
                if b_end * 64 > vis_vals[r]:
                    assert torch.equal(out_keys[r, vis_vals[r] : b_end * 64], ref_k[0, vis_vals[r] : b_end * 64])
                assert torch.equal(tmax[r, : hv // 64], ref_tm[0, : hv // 64])
                assert torch.equal(tmax[r, b_end:], ref_tm[0, b_end:])
                for t in range(hv, vis_vals[r]):
                    gk = int(out_keys[r, t].item())
                    rk = int(ref_k[0, t].item())
                    assert (gk & 0xFFFFFFFF) == (rk & 0xFFFFFFFF) == (0xFFFFFFFF - t)
                    gs, rs = key_to_f32(gk), key_to_f32(rk)
                    if math.isinf(rs):
                        assert math.isinf(gs) and gs < 0
                    else:
                        diff = abs(gs - rs)
                        worst_err = max(worst_err, diff)
                        assert diff < 1e-3, f"index_tail key score diff {diff}"
                for b in range(hv // 64, b_end):
                    assert int(tmax[r, b].item()) == int(out_keys[r, b * 64 : (b + 1) * 64].max().item())

    # Multi-stream tf_tree_index_tail_cand (S=2, nb=32768, nblk=2048, cb=8)
    torch.cuda.empty_cache()
    ratio, nb, nblk, cb = 1, 32768, 2048, 8
    specs_cand = [(p2, 20005, 0, 64), (p2, 16400, 1, 320)]
    rows, _, _, row_info = build_multi_meta(specs_cand, ring)
    R = len(row_info)
    pos = [q0 + len(path) - 1 for _, _, path, q0, _, _, _ in row_info]
    vis_vals = [(p + 1) // ratio for p in pos]
    hist_vis_vals = [q0 // ratio for _, _, _, q0, _, _, _ in row_info]
    bases = [base for _, _, _, _, _, base, _ in row_info]
    max_live = max(b + nb + 8 for b in bases)
    q = torch.randn((R, ih, idim), device=D).bfloat16()
    w = torch.randn((R, ih), device=D).bfloat16()
    live_c = byte_data(max_live, idim // 2)
    live_s = torch.randint(120, 132, (max_live, idim // 32), dtype=torch.uint8, device=D)
    tree_c = byte_data(R, idim // 2)
    tree_s = torch.randint(120, 132, (R, idim // 32), dtype=torch.uint8, device=D)
    live_bf16 = decode_e2m1_e8m0(live_c, live_s)
    tree_bf16 = decode_e2m1_e8m0(tree_c, tree_s)
    cblk = torch.full((R, nblk), -1, dtype=torch.int32, device=D)
    for r in range(R):
        tail_blk = hist_vis_vals[r] // cb
        blks = list(range(0, nblk - 3)) + [tail_blk - 1, tail_blk, tail_blk + 1]
        cblk[r, : len(blks)] = torch.tensor(blks, dtype=torch.int32, device=D)
    nout = nblk * cb
    out_keys = torch.empty((R, nout), dtype=torch.int64, device=D)
    hist_vis_t = torch.tensor(hist_vis_vals, dtype=torch.int64, device=D)
    cbase = torch.tensor(bases, dtype=torch.int64, device=D)
    kernels._index_score_cand[(R, (nout + 63) // 64)](
        q, live_bf16, live_bf16, w, hist_vis_t, out_keys, nb, nout, cbase, cblk, nblk,
        IH=ih, ID=idim, BN=64, PACKED=False, HAS_BASE=True, CB=cb, PDL=False,
    )
    driver.run(
        "index_tail_cand", (R, 1, 1), (128, 1, 1),
        q, w, tree_c, tree_s, cblk, nblk, cb, rows, out_keys, nb, ratio, 0,
    )
    vis_t = torch.tensor(vis_vals, dtype=torch.int64, device=D)
    for r, (_, _, path, q0, _, base, row0) in enumerate(row_info):
        hv = hist_vis_vals[r]
        mat = live_bf16[base : base + nb].clone()
        for t in range(hv, vis_vals[r]):
            mat[t] = tree_bf16[row0 + path[t - q0]]
        ref_k = torch.empty((1, nout), dtype=torch.int64, device=D)
        kernels._index_score_cand[(1, (nout + 63) // 64)](
            q[r : r + 1], mat, mat, w[r : r + 1], vis_t[r : r + 1], ref_k, nb, nout,
            torch.zeros(1, dtype=torch.int64, device=D), cblk[r : r + 1], nblk,
            IH=ih, ID=idim, BN=64, PACKED=False, HAS_BASE=True, CB=cb, PDL=False,
        )
        assert torch.equal(out_keys[r, : (nblk - 2) * cb], ref_k[0, : (nblk - 2) * cb])
        for j in range((nblk - 2) * cb, nout):
            assert (int(out_keys[r, j].item()) & 0xFFFFFFFF) == (int(ref_k[0, j].item()) & 0xFFFFFFFF)
    return len(cases) + 1, worst_err


def topology_multi(driver, kernels, stream_specs, ratio, pass_no):
    """Verify multi-stream window_leaves, filter_picks, attn_tail_comp, pairs, and commit for S=1..4."""
    hd, window, ring, raw = 512, 128, 144, 64
    rows, leaves_t, leaf_of, row_info = build_multi_meta(stream_specs, ring)
    R = len(row_info)
    S = len(stream_specs)
    pos = [q0 + len(path) - 1 for _, _, path, q0, _, _, _ in row_info]
    max_slot = max(slot for _, _, slot, _ in stream_specs) + 1

    history = (torch.randn((max_slot * ring, hd), device=D) * 0.07 + pass_no * 0.025).bfloat16()
    # Staged tree ring is compacted to R packed rows (wslot[r] = r, zero cross-stream collision!)
    tree = (torch.randn((R, hd), device=D) * 0.07).bfloat16()
    view = torch.zeros((R, ring, hd), dtype=torch.bfloat16, device=D)
    # Launch with grid.y = MAX_STREAMS (4) to test inactive-stream early exit (s >= leaves->num_streams)!
    driver.run("window_leaves", (window + 6, MAX_STREAMS, 1), (64, 1, 1), history, tree, view, leaves_t, window, ring, hd // 8)

    width = 64
    max_live_comp = max((base + q0 + 80) // ratio for _, q0, _, base in stream_specs)
    live = byte_data(max_live_comp, hd // 2)
    scale = torch.full((max_live_comp, hd // 16), 0x18, dtype=torch.uint8, device=D)
    staged = byte_data(R, hd // 2)
    staged_scale = torch.full((R, hd // 16), 0x20, dtype=torch.uint8, device=D)
    picks = torch.full((R, width), -1, dtype=torch.long, device=D)
    for r, p in enumerate(pos):
        groups = (p + 1) // ratio
        recent = list(range(max(0, groups - 6), groups))
        older = torch.randperm(max(0, groups - 6)).tolist()[: width - len(recent)]
        chosen = older + recent
        picks[r, : len(chosen)] = torch.tensor(chosen, dtype=torch.long, device=D)

    hist_picks = torch.empty_like(picks)
    tail_nodes = torch.empty((R, 6), dtype=torch.int32, device=D)
    tail_counts = torch.empty((R,), dtype=torch.int32, device=D)
    driver.run("filter_picks", (R, 1, 1), (256, 1, 1), picks, hist_picks, tail_nodes, tail_counts, rows, width, ratio, 0)

    heads = 16
    qrows = torch.randn((R, heads, hd), device=D).bfloat16()
    sinks = torch.full((heads,), 0.23, device=D)
    positions = torch.tensor(pos, device=D)
    zeros = torch.zeros(R, device=D, dtype=torch.long)
    wbase = torch.tensor([l * ring for l in leaf_of], device=D, dtype=torch.long)
    cbase = torch.tensor([base // ratio for _, _, _, _, _, base, _ in row_info], device=D, dtype=torch.long)

    live_decoded = decode_e2m1_e4m3(live, scale)
    sp = 8
    hb = 16
    groups_h = heads // hb
    pm = torch.empty((R * groups_h * sp * hb,), dtype=torch.float32, device=D)
    pl = torch.empty_like(pm)
    po = torch.empty((R * groups_h * sp * hb * hd,), dtype=torch.float32, device=D)
    output = torch.empty_like(qrows)
    nblk = window // 32 + (width + 31) // 32
    kernels._sparse_attn_part[(R, groups_h, sp)](
        qrows, view.flatten(0, 1), zeros[:1], live_decoded, live_decoded, hist_picks, positions,
        pm, pl, po, sinks, output, hd ** -0.5, ring, width, wbase, cbase,
        H=heads, HD=hd, HB=hb, WIN=window, BN=32, RING=True, HAS_COMP=True, PACKED=False,
        SPLITS=sp, NBLK=nblk, FINAL=False, HAS_BASE=True, num_warps=4, num_stages=1, WPF=False,
    )
    driver.run("attn_tail_comp", (R, groups_h, 1), (256, 1, 1), qrows, staged, staged_scale, tail_nodes, tail_counts, pm, pl, po, heads, float(hd ** -0.5))
    kernels._sparse_attn_merge[(R, groups_h)](pm, pl, po, sinks, output, H=heads, HD=hd, HB=hb, SPLITS=sp, num_warps=8)

    last_pos = max(pos)
    angles = torch.arange((last_pos + 1) * 32, device=D).reshape(-1, 32).float() * 0.013
    suh = torch.randn((heads, hd), device=D).half()
    xh = torch.empty_like(qrows, dtype=torch.half)
    rotated = torch.empty_like(qrows)
    kernels._sparse_attn_merge_rot2[(R, heads)](
        pm, pl, po, sinks, rotated, angles.cos(), angles.sin(), positions, suh, xh, R,
        H=heads, HD=hd, HB=hb, SPLITS=sp, RD=64, GH=heads, num_warps=4, DISCARD=False,
    )

    error = 0.0
    quantization_floor = 0.0
    for r, (si, local_r, path, q0, slot, base, row0) in enumerate(row_info):
        logical = list(range(max(0, pos[r] - window + 1), pos[r] + 1))
        expected = torch.stack([history[slot * ring + p % ring] if p < q0 else tree[row0 + path[p - q0]] for p in logical])
        got_win = view[leaf_of[r], [p % ring for p in logical]]
        assert torch.equal(got_win, expected)

        visible = []
        for j, i in enumerate(picks[r].tolist()):
            p = (i + 1) * ratio - 1
            if i < 0 or p > pos[r]:
                assert int(hist_picks[r, j]) == -1
                continue
            if p < q0:
                assert int(hist_picks[r, j]) == i
                visible.append(decode_e2m1_e4m3(live[base // ratio + i], scale[base // ratio + i]))
            else:
                assert int(hist_picks[r, j]) == -1
                visible.append(decode_e2m1_e4m3(staged[row0 + path[p - q0]], staged_scale[row0 + path[p - q0]]))
        exact = torch.cat([expected, torch.stack(visible)]).double() if visible else expected.double()

        scores = qrows[r].double() @ exact.T / math.sqrt(hd)
        weights = torch.softmax(torch.cat([scores, sinks[:, None].double()], 1), 1)[:, :-1]
        target = weights @ exact
        error = max(error, float((output[r].double() - target).abs().max()))
        quantization_floor = max(quantization_floor, float((target.bfloat16().double() - target).abs().max()))

        serial_ring = history[slot * ring : (slot + 1) * ring].clone()
        for d_i, node in enumerate(path):
            serial_ring[(q0 + d_i) % ring] = tree[row0 + node]
        serial_comp = live_decoded.clone()
        for d_i, node in enumerate(path):
            if (q0 + d_i + 1) % ratio == 0:
                serial_comp[(base + q0 + d_i) // ratio] = decode_e2m1_e4m3(staged[row0 + node], staged_scale[row0 + node])
        linear_xh = torch.empty_like(xh[:1])
        serial_rot = kernels.sparse_attn(
            q=qrows[r : r + 1], wsrc=serial_ring, comp=serial_comp, idx=picks[r : r + 1],
            wbase=zeros[:1], cbase=zeros[:1] + base // ratio, ring_rows=ring,
            scale=hd ** -0.5, window=window, ring=True, wlo=zeros[:1], pos=positions[r : r + 1], sink=sinks,
            rot=(angles.cos(), angles.sin(), 64, suh, linear_xh, heads),
        )
        assert float((rotated[r].float() - serial_rot[0].float()).abs().max()) <= 4e-3
        assert float((xh[r].float() - linear_xh[0].float()).abs().max()) <= 1e-2

    # Multi-stream tf_tree_pairs
    width_p = 128
    old_k = byte_data(max_slot * raw, 4 * width_p)
    old_s = byte_data(max_slot * raw, 4 * width_p)
    new_k = byte_data(R, 4 * width_p)
    new_s = byte_data(R, 4 * width_p)
    out_k = byte_data(2 * R, 4 * width_p)
    out_s = byte_data(2 * R, 4 * width_p)
    driver.run("pairs", (R, 1, 1), (256, 1, 1), old_k, old_s, new_k, new_s, out_k, out_s, rows, width_p, raw, ring)
    for r, (si, local_r, _, _, slot, _, row0) in enumerate(row_info):
        p = pos[r]
        g_par = -1 if stream_specs[si][0][local_r] < 0 else row0 + stream_specs[si][0][local_r]
        for j in range(2):
            want = p // 2 * 2 + j
            node = r if want == p else g_par if want < p else -1
            for old, new, out in ((old_k, new_k, out_k), (old_s, new_s, out_s)):
                assert torch.equal(out[2 * r + j], new[node] if node >= 0 else old[slot * raw + want % raw])

    # Multi-stream tf_tree_commit across all S streams simultaneously with distinct path lengths!
    stream_paths = []
    r0 = 0
    for parents, q0, slot, base in stream_specs:
        paths = []
        for r, p in enumerate(parents):
            paths.append([r] if p < 0 else paths[p] + [r])
        longest = max(paths, key=len)
        stream_paths.append((longest, q0, slot, base, r0))
        r0 += len(parents)

    for step in range(1, max(len(x[0]) for x in stream_paths) + 1):
        c_streams = (CommitStream * MAX_STREAMS)()
        descriptors = []
        buffers = []
        max_dst = max(max_slot * ring, max_slot * raw, max(b + q + 64 for _, q, _, b, _ in stream_paths)) + 16
        for kind in (0, 0, 1, 1, 2, 2, 3, 3, 4):
            words = 7 if kind != 4 else 19
            src = byte_data(R, 4 * words)
            dst = byte_data(max_dst, 4 * words)
            ref = dst.clone()
            tap_off = 0
            for si, (longest, q0, slot, base, row0) in enumerate(stream_paths):
                cnt = min(step, len(longest))
                chosen = [row0 + x for x in longest[:cnt]]
                end_pos = base + q0 + 32
                c_streams[si] = CommitStream(q0, slot, base, end_pos, cnt, tap_off, (I * 6)(*chosen))
                for j, gnode in enumerate(chosen):
                    p = q0 + j
                    target = [slot * ring + p % ring, slot * raw + p % raw, base + p, (base + p) // 2 if p % 2 else end_pos // 2 - 1, tap_off + j][kind]
                    ref[target] = src[gnode]
                tap_off += cnt
            descriptors += [src.data_ptr(), dst.data_ptr(), words | (kind << 32)]
            buffers.append((src, dst, ref))
        planes = torch.tensor(descriptors, dtype=torch.long, device=D)
        c = Commit(ring, raw, S, 0, c_streams)
        driver.run("commit", (len(buffers), 1, 1), (256, 1, 1), planes, c)
        for _, dst, ref in buffers:
            assert torch.equal(dst, ref)

    return error, quantization_floor


def proposal_keys(driver, shards, k, previous=None, slots=None, caches=None, stages=None):
    """Run the same tile reduction and rank-major TP2 merge as ProposalPass.select."""
    rows, cols = shards[0].shape
    parts = []
    null = P()
    for rank, src in enumerate(shards):
        width = cols
        mode = int(previous is not None)
        while True:
            tiles = (width + 1023) // 1024
            part = torch.empty((rows, tiles * k), dtype=torch.long, device=D)
            driver.run("draft_select", (tiles, rows, 1), (256, 1, 1), src, part,
                       width, src.stride(0), rank * cols, k, mode,
                       previous if previous is not None else null, 1,
                       slots if slots is not None else null,
                       caches[rank] if caches is not None else null,
                       stages[rank] if stages is not None else null)
            if tiles == 1:
                parts.append(part)
                break
            src, width, mode = part, tiles * k, 2
    ranks = torch.stack(parts)
    result = torch.empty_like(parts[0])
    driver.run("draft_merge", (rows, 1, 1), (256, 1, 1), ranks, result, k)
    return result


def decode_keys(keys):
    ids = (~keys) & 0xffffffff
    high = (keys >> 32) & 0xffffffff
    bits = high ^ torch.where(high >> 31 != 0, 0x80000000, 0xffffffff)
    return ids, bits.to(torch.int32).view(torch.float32)


def proposal_params(rows):
    b = b"".join(struct.pack("<QQfIff", *row) for row in rows)
    return torch.tensor(list(b), dtype=torch.uint8, device=D)


def test_draft_policies(driver):
    cols, rows, dim = 3221, 2, 64
    torch.manual_seed(42)
    # Deliberate ties at the cut, in multiple tiles and across ranks.
    base = torch.randint(-96, 96, (rows, 2 * cols), device=D).float() / 16
    shards = [x.contiguous() for x in base.chunk(2, dim=1)]
    prev = torch.tensor([1, 4], device=D)
    emb = torch.randint(-8, 8, (2 * cols, dim), device=D).bfloat16() / 16
    head = torch.randint(-8, 8, (2 * cols, dim), device=D).half() / 16
    bias = (emb[prev].half() @ head.T).half().float()
    order = base.argsort(descending=True, stable=True)
    params = proposal_params([(11, 80, 0., 20, .95, 0.), (7, 12, 1.4, 20, .95, .01)])
    slots = torch.full((2 * cols,), -1, device=D, dtype=torch.int32)
    slots[1] = 0
    caches = [b[:1].half().contiguous() for b in bias.chunk(2, dim=1)]
    stages = [b.half().contiguous() for b in bias.chunk(2, dim=1)]
    for k in (1, 7, 64, 256):
        keys = proposal_keys(driver, shards, k)
        ids, vals = decode_keys(keys)
        assert torch.equal(ids, order[:, :k]) and torch.equal(vals, base.gather(1, ids))
        scores = torch.empty_like(keys)
        driver.run("draft_bias", ((k + 7) // 8, rows, 1), (256, 1, 1),
                   keys, prev, 1, 1, 1, 0, k, emb, head, dim, scores)
        ids2, z = decode_keys(scores)
        assert torch.equal(ids, ids2) and torch.equal(z, (base + bias).gather(1, ids))
        out = torch.empty((rows, 2), dtype=torch.long, device=D)
        driver.run("draft_choose", (rows, 1, 1), (256, 1, 1),
                   scores, k, params, 0, 1, out, 2, P())
        # Stable score then global token id, followed by the request's keyed race.
        def mix(x):
            mask = (1 << 64) - 1
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
            return x ^ (x >> 31)
        def ordered(i):
            return sorted(zip(z[i].tolist(), ids[i].tolist()), key=lambda pair: (-pair[0], pair[1]))
        assert out[0, 1].item() == ordered(0)[0][1]
        ranked = ordered(1)
        cand = ranked[:20]
        ws = [math.exp((v - cand[0][0]) / 1.4) for v, _ in cand]
        seed = mix(mix(7 + 0x9E3779B97F4A7C15) ^ ((12 * 0xD1B54A32D192ED03) & ((1 << 64) - 1)))
        race = [(math.log(w) - math.log(-math.log(((mix(seed ^ token) >> 41) + .5) / 2**23)), token)
                for i, ((_, token), w) in enumerate(zip(cand, ws))
                if w >= .01 and sum(ws[:i]) < .95 * sum(ws)]
        assert out[1, 1].item() == max(race)[1]
        stats = torch.empty((2, rows, 12), dtype=torch.int32, device=D)
        driver.run("draft_choose", (rows, 1, 1), (256, 1, 1),
                   scores, k, params, 0, 1, out, 2, stats)
        assert stats[0, 0, 4].item() == out[0, 1].item()
        assert stats[0, 0, 9].view(torch.float32).item() == 1.
        assert torch.equal(stats[0, 1, 4:4+min(k,4)].long(),
                           torch.tensor([t for _, t in ranked[:4]], device=D))
        assert abs(stats[0, 1, 9].view(torch.float32).item() - sum(math.exp((v-ranked[0][0])/1.4) for v,_ in ranked)) < 0.0002
    dense = proposal_keys(driver, shards, 64, prev, slots, caches, stages)
    assert torch.equal(decode_keys(dense)[0], (base + bias).argsort(descending=True, stable=True)[:, :64])
    # Full-vocabulary tree weights and the exact point mass for a greedy sibling stream.
    work = torch.zeros(11200 // 4, dtype=torch.int32, device=D)
    driver.run("build_init", (rows,1,1), (32,1,1), prev, work, 1, 0, 1)
    ntiles = (cols + 255) // 256
    ranks = torch.empty((2,rows,12), dtype=torch.int32, device=D)
    for r in range(2):
        part = torch.empty((rows,ntiles,12), dtype=torch.int32, device=D)
        driver.run("draft_scaled_tiles", (ntiles,rows,1), (256,1,1), shards[r], stages[r], caches[r],
                   slots, work, 0, 1, 1, cols, r*cols, part, ntiles, params)
        driver.run("markov_rank_batch", (1,rows,1), (256,1,1), part, work, 1, ntiles, ranks[r])
    driver.run("draft_point", (rows,1,1), (32,1,1), ranks, params, work, 1)
    assert ranks[0,0,4].item() == (base+bias)[0].argmax().item()
    assert ranks[:,0,9].view(torch.float32).sum().item() == 1.
    stats = ranks.view(torch.float32)[:,1]
    lse = torch.logsumexp(stats[:,8].double() + stats[:,9].double().log(), 0)
    assert abs(float(lse - torch.logsumexp((base+bias)[1].double()/1.4, 0))) < 2e-6
    # Reuse a captured two-stream tree at the same shape. Positions, anchors
    # and sampler temperatures are request data, including after slot reuse.
    steps, width, budget, w_next = 3, 64, 7, 8
    frontier = torch.empty((16, width), device=D, dtype=torch.long)
    rank_stats = torch.empty((32,12), device=D, dtype=torch.int32)
    tree_out = torch.empty((rows,ct.sizeof(PackedOut)), device=D, dtype=torch.uint8)
    anchors = torch.zeros((rows,steps+1), device=D, dtype=torch.long)
    anchors[:,0] = prev
    base_rows = base.repeat_interleave(steps, dim=0)
    cands = proposal_keys(driver, [x.contiguous() for x in base_rows.chunk(2,dim=1)], width)
    def build():
        driver.run("build_init", (rows,1,1), (32,1,1), anchors, work, steps+1, 0, w_next)
        for level in range(steps):
            w = w_next if level else 1
            count = rows*w
            driver.run("draft_bias", (8,count,1), (256,1,1), cands, work, 1, w, steps,
                       level, width, emb, head, dim, frontier)
            driver.run("draft_choose", (count,1,1), (256,1,1), frontier,width,params,level,w,anchors,steps+1,rank_stats)
            driver.run("build_step", (rows,1,1), (32,1,1), rank_stats,work,anchors,tree_out,
                       level,steps+1,w,w_next,count,0.15,budget,3,0,int(level+1==steps))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        build()
    for greedy in (0, 1, 0):
        temps = [1.4,1.4]
        temps[greedy] = 0.
        params.copy_(proposal_params([(17,12,t,20,.95,0.) for t in temps]))
        anchors[:,0] = prev if greedy == 0 else prev.flip(0)
        graph.replay()
        trees = [PackedOut.from_buffer_copy(x.numpy().tobytes()) for x in tree_out.cpu()]
        assert trees[greedy].len == steps+1
        assert list(trees[greedy].parents[:steps+1]) == [-1,0,1,2]
        assert list(trees[greedy].p_draft[:steps+1]) == [1.]*(steps+1)
        assert trees[1-greedy].p_draft[1] < 1.
        assert [x.tokens[0] for x in trees] == anchors[:,0].tolist()
    print("Draft GPU parity: K=1,7,64,256, dense/cached and sparse bias, keyed proposals, greedy and sampled trees", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cubin", type=Path)
    parser.add_argument("kernel_source", type=Path, help="local stock deepseek_v41/cuda/kernels.py")
    args = parser.parse_args()
    sys.path.insert(0, str(args.kernel_source.resolve().parent))
    import kernels

    kernels.set_switch("pdl", False)
    kernels.L2_DISCARD = False
    assert torch.cuda.get_device_capability() == (7, 5)
    torch.manual_seed(37)
    driver = Driver(args.cubin)
    test_draft_policies(driver)
    n_build, lse_err = test_gpu_tree_builder(driver)
    torch.cuda.empty_cache()
    n_idx, idx_err = test_zero_copy_indexer(driver, kernels)
    torch.cuda.empty_cache()

    # Single-stream (S=1) topologies
    t1 = [-1, 0, 1, 2, 3, 4]
    t2 = [-1, 0, 0, 1, 2, 3, 4]
    t3 = [-1, 0, 1, 0, 3, 2, 1, 5, 7]
    t4 = [-1, 0, 0, 1, 0, 3, 2, 6, 5, 1, 8, 2]
    s1_cases = [[(p, q, 1, 32)] for p in (t1, t2, t3, t4) for q in (0, 143)]

    # Multi-stream (S=2, 3, 4) concurrent batches with distinct q0s, slots, and non-overlapping bases!
    p_s2 = [-1, 0, 0, 1, 2, 3, 4]  # 7 rows (2*7 = 14 <= 16)
    p_s3 = [-1, 0, 0, 1, 2]        # 5 rows (3*5 = 15 <= 16)
    p_s4 = [-1, 0, 0, 1]           # 4 rows (4*4 = 16 <= 16)
    multi_cases = [
        [(p_s2, 143, 0, 32), (p_s2, 0, 1, 512)],
        [(p_s2, 255, 2, 32), (t1, 144, 0, 640)],
        [(p_s3, 0, 0, 32), (p_s3, 143, 1, 400), (p_s3, 254, 2, 800)],
        [(p_s4, 0, 0, 32), (p_s4, 143, 1, 320), (p_s4, 144, 2, 640), (p_s4, 255, 3, 960)],
    ]

    values = [
        topology_multi(driver, kernels, specs, ratio, bank)
        for specs in (s1_cases + multi_cases)
        for ratio in (1, 2)
        for bank in (0, 1)
    ]
    worst, floor = map(max, zip(*values))
    print(
        torch.cuda.get_device_name(),
        f"{n_build} GPU tree-builder configs (S=1..4) + {n_idx} zero-copy indexer modes (S=1..4, max_err={idx_err:.2e}) +",
        f"{len(values)} zero-copy attention+commit cases (S=1..4): max_abs={worst:.6f} (FP64->BF16 floor={floor:.6f}), TP2 LSE err={lse_err:.2e}",
        flush=True,
    )
    assert worst <= 2.0 * floor and worst <= 2e-3, "absolute BF16 vs unrounded FP64 gate (within 2x BF16 quantization floor)"


if __name__ == "__main__":
    main()
