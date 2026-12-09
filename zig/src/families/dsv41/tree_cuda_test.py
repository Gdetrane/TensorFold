"""Run r37 v2 CUDA byte-layout, zero-sync tree builder, zero-copy indexer, and attention parity checks on sm_75."""
import argparse
import ctypes as ct
import math
import sys
from pathlib import Path

import torch

I = ct.c_int
F = ct.c_float
P = ct.c_void_p
D = "cuda"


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


class Commit(ct.Structure):
    _fields_ = [(name, I) for name in ("q0", "slot", "base", "end", "ring_rows", "raw_rows", "n")] + [("path", I * 6)]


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


def ref_best_first(expand_fn, pending, tau, max_draft, max_branch, steps):
    """Exact Python reference of v1 tree_spec.build (greedy best-first, insertion-order tie-break)."""
    tokens = [pending]
    parents = [-1]
    depths = [0]
    masks = [1]
    p_draft = [1.0]
    ranks = [0]
    queue = []  # list of (score, parent, tok, prob, rank)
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
    """Verify zero-sync on-GPU batched level-synchronous tree builder against exact best-first reference."""
    cols = 64640
    vocab = 2 * cols
    n_tiles = (cols + 255) // 256
    rank_dim = 32  # synthetic low-rank Markov bias table on GPU
    torch.manual_seed(137)

    # Create synthetic rank-0 and rank-1 base[5, cols] and Markov bias table for vocab tokens.
    emb = torch.randn(vocab, rank_dim, device=D, dtype=torch.float16) * 0.25
    head = torch.randn(2, cols, rank_dim, device=D, dtype=torch.float16) * 0.25
    # Cache first 256 tokens (pad token = 14)
    cached_ids = list(range(256))
    cached_ids[0] = 14
    cached_ids[14] = 0
    slot_table = torch.full((vocab,), -1, dtype=torch.int32, device=D)
    for idx, tok in enumerate(cached_ids):
        slot_table[tok] = idx
    cache = [torch.empty((256, cols), dtype=torch.float16, device=D) for _ in range(2)]
    for rk in range(2):
        cache[rk] = (emb[cached_ids] @ head[rk].T).half()

    configs = [
        (0.15, 8, 3, 5, 12.0, 42),
        (0.12, 11, 3, 5, 10.0, 300),
        (0.50, 8, 3, 5, 4.0, 777),    # cold threshold -> forces primary depth-1, keeps primary chain in dr_out
        (0.05, 15, 4, 5, 6.0, 500),   # max width B=15, max_branch=4, pruning active
        (0.25, 8, 3, 1, 8.0, 14),     # finite depth steps=1, cached pending token
    ]

    worst_lse_err = 0.0
    for tau, max_draft, max_branch, steps, peak, pending in configs:
        base = [torch.randn(5, cols, device=D, dtype=torch.float32) + 300.0 for _ in range(2)]
        # Plant sharp peaks so branches form with realistic probabilities + exact cross-rank ties
        for lv in range(5):
            base[0][lv, 37 + lv] = 300.0 + peak
            base[1][lv, 37 + lv] = 300.0 + peak  # tie across ranks!
            base[0][lv, 100 + lv] = 300.0 + peak - 0.35
            base[1][lv, 200 + lv] = 300.0 + peak - 0.85

        w_max = min(16, max_draft + 1)
        state = torch.zeros(4096 // 4, dtype=torch.int32, device=D)  # >= sizeof(TreeBuildState)
        dr_out = torch.zeros(steps + 1, dtype=torch.int64, device=D)
        dr_out[0] = pending
        tree_out_dev = torch.zeros(ct.sizeof(PackedOut) // 4, dtype=torch.int32, device=D)
        partials = [torch.empty((w_max * n_tiles, 12), dtype=torch.int32, device=D) for _ in range(2)]
        local = [torch.empty((w_max, 12), dtype=torch.int32, device=D) for _ in range(2)]
        ranks_buf = torch.empty((2 * w_max, 12), dtype=torch.int32, device=D)
        stage = [torch.empty((w_max, cols), dtype=torch.float16, device=D) for _ in range(2)]

        driver.run("build_init", (1, 1, 1), (32, 1, 1), dr_out, state, 14, w_max)

        for lv in range(steps):
            w_cur = 1 if lv == 0 else w_max
            # Emulate tri_markov._bias on both ranks from state.batch_tokens[0..w_cur-1]
            batch_toks = state[: 2 * w_cur].view(torch.int64)
            for rk in range(2):
                for b in range(w_cur):
                    tok_val = int(batch_toks[b].item())
                    if int(slot_table[tok_val].item()) < 0:
                        stage[rk][b] = (emb[tok_val] @ head[rk].T).half()
                driver.run(
                    "markov_tiles_batch",
                    (n_tiles, w_cur, 1),
                    (256, 1, 1),
                    base[rk][lv],
                    stage[rk],
                    cache[rk],
                    slot_table,
                    state,
                    cols,
                    rk * cols,
                    partials[rk],
                    n_tiles,
                )
                driver.run("markov_rank_batch", (1, w_cur, 1), (256, 1, 1), partials[rk], state, n_tiles, local[rk])
            # All-gather ranks[0..w_cur-1] = rank 0, ranks[w_cur..2*w_cur-1] = rank 1
            ranks_buf[:w_cur].copy_(local[0][:w_cur])
            ranks_buf[w_cur : 2 * w_cur].copy_(local[1][:w_cur])
            if lv == 0:
                # Check TP2 LSE accuracy on root
                r0 = local[0][0].view(torch.float32).cpu()
                r1 = local[1][0].view(torch.float32).cpu()
                mmax = max(float(r0[8]), float(r1[8]))
                mass = float(r0[9]) * math.exp(float(r0[8]) - mmax) + float(r1[9]) * math.exp(float(r1[8]) - mmax)
                full_logits = torch.cat(
                    [base[rk][0] + (emb[pending] @ head[rk].T).half().float() for rk in range(2)]
                ).double()
                worst_lse_err = max(worst_lse_err, abs(mmax + math.log(mass) - float(torch.logsumexp(full_logits, 0))))

            driver.run(
                "build_step",
                (1, 1, 1),
                (32, 1, 1),
                ranks_buf,
                state,
                dr_out,
                tree_out_dev,
                lv,
                w_cur,
                w_max,
                float(tau),
                max_draft,
                max_branch,
                14,
                int(lv + 1 == steps),
            )

        torch.cuda.synchronize()
        raw_bytes = tree_out_dev.cpu().numpy().tobytes()
        got = PackedOut.from_buffer_copy(raw_bytes)

        # Reference best-first builder in FP32 matching GPU softmax arithmetic
        cache_ref = {}

        def expand_ref(d, prev):
            key = (d, prev)
            if key in cache_ref:
                return cache_ref[key]
            logits = torch.cat([base[rk][d] + (emb[prev] @ head[rk].T).half().float() for rk in range(2)])
            lse = float(torch.logsumexp(logits.double(), 0))
            order = torch.argsort(logits, descending=True, stable=True)[:4]
            ids = order.cpu().tolist()
            probs = [math.exp(float(logits[i].item()) - lse) for i in ids]
            cache_ref[key] = (ids, probs)
            return ids, probs

        r_tok, r_par, r_dep, r_msk, r_p, r_rk = ref_best_first(expand_ref, pending, tau, max_draft, max_branch, steps)
        assert got.len == len(r_tok), f"len mismatch for cfg={(tau,max_draft,max_branch,steps)}: {got.len} vs {len(r_tok)}"
        for i in range(got.len):
            assert got.tokens[i] == r_tok[i], f"token[{i}] {got.tokens[i]} vs {r_tok[i]}"
            assert got.parents[i] == r_par[i], f"parent[{i}] {got.parents[i]} vs {r_par[i]}"
            assert got.depths[i] == r_dep[i], f"depth[{i}] {got.depths[i]} vs {r_dep[i]}"
            assert got.mask[i] == r_msk[i], f"mask[{i}] {got.mask[i]:#x} vs {r_msk[i]:#x}"
            assert got.ranks[i] == r_rk[i], f"rank[{i}] {got.ranks[i]} vs {r_rk[i]}"
            assert abs(got.p_draft[i] - r_p[i]) < 1e-5, f"p_draft[{i}] {got.p_draft[i]} vs {r_p[i]}"

        # Verify dr_out[0..steps] matches exact linear Markov chain bit-for-bit!
        lin = [pending]
        for lv in range(steps):
            ids, _ = expand_ref(lv, lin[-1])
            lin.append(ids[0])
        assert dr_out.cpu().tolist() == lin, f"linear fallback mismatch: {dr_out.cpu().tolist()} vs {lin}"

    assert worst_lse_err < 1e-5
    return worst_lse_err


def test_zero_copy_indexer(driver, kernels):
    """Verify zero-copy live-history _index_score + tf_tree_index_tail* across all 4 modes & 64-tile boundaries."""
    ih, idim, base, slot, ring = 32, 128, 64, 1, 144
    parents = [-1, 0, 0, 1, 2, 3, 1, 4, 5]
    n = len(parents)
    paths = []
    for r, p in enumerate(parents):
        paths.append([r] if p < 0 else paths[p] + [r])

    worst_err = 0.0
    cases = [
        (1, 254, 1024, False, False, False),
        (2, 255, 1024, False, False, False),  # odd q0 ratio=2!
        (1, 4094, 8192, True, True, True),    # crosses 64-tile boundary with DEAD_PAD + cand!
        (1, 4096, 8192, True, False, True),   # starts right ON 64-tile boundary with DEAD_PAD!
        (2, 8191, 8192, True, True, True),    # ratio=2 odd q0 crossing 64-tile boundary (hist_vis=4095)
        (2, 8192, 8192, True, False, True),   # ratio=2 even q0 right ON 64-tile boundary (hist_vis=4096)
    ]
    for ratio, q0, nb, keys_mode, has_cand, dead_pad in cases:
        pos = [q0 + len(path) - 1 for path in paths]
        vis_vals = [(p + 1) // ratio for p in pos]
        hist_vis_val = q0 // ratio
        rows = torch.tensor(
            [[pos[i], sum(1 << j for j in path), slot * ring, parents[i], base] for i, path in enumerate(paths)],
            device=D,
            dtype=torch.int32,
        )
        q = torch.randn((n, ih, idim), device=D).bfloat16()
        w = torch.randn((n, ih), device=D).bfloat16()
        live_c = byte_data(base // ratio + nb + 8, idim // 2)
        live_s = torch.randint(120, 132, (len(live_c), idim // 32), dtype=torch.uint8, device=D)
        tree_c = byte_data(n, idim // 2)
        tree_s = torch.randint(120, 132, (n, idim // 32), dtype=torch.uint8, device=D)
        live_bf16 = decode_e2m1_e8m0(live_c, live_s)
        tree_bf16 = decode_e2m1_e8m0(tree_c, tree_s)

        vis_t = torch.tensor(vis_vals, dtype=torch.int64, device=D)
        hist_vis_t = torch.full((n,), hist_vis_val, dtype=torch.int64, device=D)
        cbase = torch.full((n,), base // ratio, dtype=torch.int64, device=D)
        cb = 8
        cand = (torch.rand((n, nb // cb), device=D) > 0.2).to(torch.uint8) if has_cand else torch.empty(1, dtype=torch.uint8, device=D)
        nt = (nb + 63) // 64

        if not keys_mode:
            out_f32 = torch.empty((n, nb), dtype=torch.float32, device=D)
            kernels._index_score[(n, nt)](
                q, live_bf16, live_bf16, w, hist_vis_t, out_f32, nb, cbase, hist_vis_t, 0, out_f32, nt,
                IH=ih, ID=idim, BN=64, PACKED=False, HAS_BASE=True, PDL=False, HAS_CAND=False, CB=cb,
                KEYS=False, HAS_TMAX=False, SKIP_DEAD=True, DEAD_PAD=False,
            )
            driver.run(
                "index_tail", (n, 1, 1), (128, 1, 1),
                q, w, tree_c, tree_s, cand, nb // cb if has_cand else 0, cb, rows,
                out_f32, out_f32, out_f32, nb, nt, ratio, 0, 0, 0, 0, 0,
            )
            # Exact reference per row
            for r, path in enumerate(paths):
                mat = live_bf16[base // ratio : base // ratio + nb].clone()
                for t in range(hist_vis_val, vis_vals[r]):
                    end = (t + 1) * ratio - 1
                    mat[t] = tree_bf16[path[end - q0]]
                ref = torch.empty((1, nb), dtype=torch.float32, device=D)
                kernels._index_score[(1, nt)](
                    q[r : r + 1], mat, mat, w[r : r + 1], vis_t[r : r + 1], ref, nb,
                    torch.zeros(1, dtype=torch.int64, device=D), vis_t[r : r + 1], 0, ref, nt,
                    IH=ih, ID=idim, BN=64, PACKED=False, HAS_BASE=True, PDL=False, HAS_CAND=False, CB=cb,
                    KEYS=False, HAS_TMAX=False, SKIP_DEAD=True, DEAD_PAD=False,
                )
                # History must be BIT-EXACT; tail within FP32 dot tolerance (~1e-4)
                assert torch.equal(out_f32[r, :hist_vis_val], ref[0, :hist_vis_val])
                assert torch.equal(out_f32[r, vis_vals[r] :], ref[0, vis_vals[r] :])
                if vis_vals[r] > hist_vis_val:
                    diff = float((out_f32[r, hist_vis_val : vis_vals[r]] - ref[0, hist_vis_val : vis_vals[r]]).abs().max())
                    worst_err = max(worst_err, diff)
                    assert diff < 1e-3, f"index_tail f32 diff {diff}"
        else:
            out_keys = torch.full((n, nb), 0x1234567, dtype=torch.int64, device=D)  # poison to verify DEAD_PAD init!
            tmax = torch.empty((n, nt), dtype=torch.int64, device=D)
            kernels._index_score[(n, nt)](
                q, live_bf16, live_bf16, w, hist_vis_t, out_keys, nb, cbase,
                cand if has_cand else hist_vis_t, nb // cb if has_cand else 0, tmax, nt,
                IH=ih, ID=idim, BN=64, PACKED=False, HAS_BASE=True, PDL=False, HAS_CAND=has_cand, CB=cb,
                KEYS=True, HAS_TMAX=True, SKIP_DEAD=True, DEAD_PAD=dead_pad,
            )
            driver.run(
                "index_tail", (n, 1, 1), (128, 1, 1),
                q, w, tree_c, tree_s, cand, nb // cb if has_cand else 0, cb, rows,
                out_keys, out_keys, tmax, nb, nt, ratio, 1, int(has_cand), 1, int(dead_pad), 0,
            )
            for r, path in enumerate(paths):
                mat = live_bf16[base // ratio : base // ratio + nb].clone()
                for t in range(hist_vis_val, vis_vals[r]):
                    end = (t + 1) * ratio - 1
                    mat[t] = tree_bf16[path[end - q0]]
                ref_k = torch.full((1, nb), 0x1234567, dtype=torch.int64, device=D)
                ref_tm = torch.empty((1, nt), dtype=torch.int64, device=D)
                kernels._index_score[(1, nt)](
                    q[r : r + 1], mat, mat, w[r : r + 1], vis_t[r : r + 1], ref_k, nb,
                    torch.zeros(1, dtype=torch.int64, device=D),
                    cand[r : r + 1] if has_cand else vis_t[r : r + 1], nb // cb if has_cand else 0, ref_tm, nt,
                    IH=ih, ID=idim, BN=64, PACKED=False, HAS_BASE=True, PDL=False, HAS_CAND=has_cand, CB=cb,
                    KEYS=True, HAS_TMAX=True, SKIP_DEAD=True, DEAD_PAD=dead_pad,
                )
                # Every non-tail tile in tmax is bit-exact; every touched tail tile has exact initialized -inf keys!
                b_end = (vis_vals[r] + 63) // 64
                assert torch.equal(out_keys[r, :hist_vis_val], ref_k[0, :hist_vis_val])
                if b_end * 64 > vis_vals[r]:
                    assert torch.equal(out_keys[r, vis_vals[r] : b_end * 64], ref_k[0, vis_vals[r] : b_end * 64])
                assert torch.equal(tmax[r, : hist_vis_val // 64], ref_tm[0, : hist_vis_val // 64])
                assert torch.equal(tmax[r, b_end:], ref_tm[0, b_end:])
                # Verify decoded scores on tail positions match within 1e-3 and indices match bit-for-bit!
                for t in range(hist_vis_val, vis_vals[r]):
                    gk = int(out_keys[r, t].item())
                    rk = int(ref_k[0, t].item())
                    assert (gk & 0xFFFFFFFF) == (rk & 0xFFFFFFFF) == (0xFFFFFFFF - t)
                    def key_to_f32(kv):
                        import struct
                        hi = (kv >> 32) & 0xFFFFFFFF
                        bits = hi if hi < 0x80000000 else (hi ^ 0x7FFFFFFF)
                        return struct.unpack("f", struct.pack("I", bits))[0]
                    gs, rs = key_to_f32(gk), key_to_f32(rk)
                    if math.isinf(rs):
                        assert math.isinf(gs) and gs < 0
                    else:
                        diff = abs(gs - rs)
                        worst_err = max(worst_err, diff)
                        assert diff < 1e-3, f"index_tail key score diff {diff}"
                # Verify tmax on touched tail tiles equals max(out_keys[r, b*64:(b+1)*64])!
                for b in range(hist_vis_val // 64, b_end):
                    assert int(tmax[r, b].item()) == int(out_keys[r, b * 64 : (b + 1) * 64].max().item())

    # Test tf_tree_index_tail_cand (long context nb=32768, cblk nblk=2048, cb=8)
    ratio, q0, nb, nblk, cb = 1, 20005, 32768, 2048, 8
    pos = [q0 + len(path) - 1 for path in paths]
    vis_vals = [(p + 1) // ratio for p in pos]
    hist_vis_val = q0 // ratio
    rows = torch.tensor(
        [[pos[i], sum(1 << j for j in path), slot * ring, parents[i], base] for i, path in enumerate(paths)],
        device=D,
        dtype=torch.int32,
    )
    q = torch.randn((n, ih, idim), device=D).bfloat16()
    w = torch.randn((n, ih), device=D).bfloat16()
    live_c = byte_data(base + nb + 8, idim // 2)
    live_s = torch.randint(120, 132, (len(live_c), idim // 32), dtype=torch.uint8, device=D)
    tree_c = byte_data(n, idim // 2)
    tree_s = torch.randint(120, 132, (n, idim // 32), dtype=torch.uint8, device=D)
    live_bf16 = decode_e2m1_e8m0(live_c, live_s)
    tree_bf16 = decode_e2m1_e8m0(tree_c, tree_s)
    cblk = torch.full((n, nblk), -1, dtype=torch.int32, device=D)
    tail_blk = hist_vis_val // cb
    for r in range(n):
        blks = list(range(0, nblk - 3)) + [tail_blk - 1, tail_blk, tail_blk + 1]
        cblk[r, : len(blks)] = torch.tensor(blks, dtype=torch.int32, device=D)
    nout = nblk * cb
    out_keys = torch.empty((n, nout), dtype=torch.int64, device=D)
    hist_vis_t = torch.full((n,), hist_vis_val, dtype=torch.int64, device=D)
    cbase = torch.full((n,), base, dtype=torch.int64, device=D)
    kernels._index_score_cand[(n, (nout + 63) // 64)](
        q, live_bf16, live_bf16, w, hist_vis_t, out_keys, nb, nout, cbase, cblk, nblk,
        IH=ih, ID=idim, BN=64, PACKED=False, HAS_BASE=True, CB=cb, PDL=False,
    )
    driver.run(
        "index_tail_cand", (n, 1, 1), (128, 1, 1),
        q, w, tree_c, tree_s, cblk, nblk, cb, rows, out_keys, nb, ratio, 0,
    )
    vis_t = torch.tensor(vis_vals, dtype=torch.int64, device=D)
    for r, path in enumerate(paths):
        mat = live_bf16[base : base + nb].clone()
        for t in range(hist_vis_val, vis_vals[r]):
            mat[t] = tree_bf16[path[t - q0]]
        ref_k = torch.empty((1, nout), dtype=torch.int64, device=D)
        kernels._index_score_cand[(1, (nout + 63) // 64)](
            q[r : r + 1], mat, mat, w[r : r + 1], vis_t[r : r + 1], ref_k, nb, nout,
            torch.zeros(1, dtype=torch.int64, device=D), cblk[r : r + 1], nblk,
            IH=ih, ID=idim, BN=64, PACKED=False, HAS_BASE=True, CB=cb, PDL=False,
        )
        # Non-tail blocks bit-exact; tail entries match in index + score!
        assert torch.equal(out_keys[r, : (nblk - 2) * cb], ref_k[0, : (nblk - 2) * cb])
        for j in range((nblk - 2) * cb, nout):
            gk = int(out_keys[r, j].item())
            rk = int(ref_k[0, j].item())
            assert (gk & 0xFFFFFFFF) == (rk & 0xFFFFFFFF)
    return worst_err


def assign_leaves(parents, paths, q0, slot_base):
    n = len(parents)
    has_child = [False] * n
    for r in range(1, n):
        if parents[r] >= 0:
            has_child[parents[r]] = True
    leaf_masks = []
    leaf_depths = []
    for r in range(n):
        if not has_child[r]:
            leaf_masks.append(sum(1 << j for j in paths[r]))
            leaf_depths.append(len(paths[r]) - 1)
    leaf_of = []
    for r in range(n):
        bit = 1 << r
        leaf_of.append(next(l for l, m in enumerate(leaf_masks) if m & bit))
    buf = [len(leaf_masks), q0, slot_base, 0] + leaf_masks + [0] * (16 - len(leaf_masks)) + leaf_depths + [0] * (16 - len(leaf_depths))
    return torch.tensor(buf, dtype=torch.int32, device=D), leaf_of, len(leaf_masks)


def topology(driver, kernels, parents, q0, ratio, pass_no):
    hd, window, ring, raw, slot, base = 512, 128, 144, 64, 1, 32
    n = len(parents)
    paths = []
    for r, p in enumerate(parents):
        paths.append([r] if p < 0 else paths[p] + [r])
    pos = [q0 + len(path) - 1 for path in paths]
    rows = torch.tensor(
        [[pos[i], sum(1 << j for j in path), slot * ring, parents[i], base] for i, path in enumerate(paths)],
        device=D,
        dtype=torch.int32,
    )
    leaves_t, leaf_of, n_leaves = assign_leaves(parents, paths, q0, slot * ring)
    history = (torch.randn((2 * ring, hd), device=D) * 0.07 + pass_no * 0.025).bfloat16()
    tree = (torch.randn((ring, hd), device=D) * 0.07).bfloat16()
    view = torch.zeros((n, ring, hd), dtype=torch.bfloat16, device=D)
    driver.run("window_leaves", (window + 6, 1, 1), (64, 1, 1), history, tree, view, leaves_t, window, ring, hd // 8)

    width = 64
    last = max(pos)
    live = byte_data((base + last + 70) // ratio, hd // 2)
    scale = torch.full((len(live), hd // 16), 0x18, dtype=torch.uint8, device=D)  # E4M3 0.0625
    staged = byte_data(n, hd // 2)
    staged_scale = torch.full((n, hd // 16), 0x20, dtype=torch.uint8, device=D)  # E4M3 0.125
    picks = torch.full((n, width), -1, dtype=torch.long, device=D)
    for r, p in enumerate(pos):
        groups = (p + 1) // ratio
        recent = list(range(max(0, groups - 6), groups))
        older = torch.randperm(max(0, groups - 6)).tolist()[: width - len(recent)]
        chosen = older + recent
        picks[r, : len(chosen)] = torch.tensor(chosen, dtype=torch.long, device=D)

    hist_picks = torch.empty_like(picks)
    tail_nodes = torch.empty((n, 6), dtype=torch.int32, device=D)
    tail_counts = torch.empty((n,), dtype=torch.int32, device=D)
    driver.run("filter_picks", (n, 1, 1), (256, 1, 1), picks, hist_picks, tail_nodes, tail_counts, rows, width, ratio, 0)

    heads = 16
    qrows = torch.randn((n, heads, hd), device=D).bfloat16()
    sinks = torch.full((heads,), 0.23, device=D)
    positions = torch.tensor(pos, device=D)
    zeros = torch.zeros(n, device=D, dtype=torch.long)
    wbase = torch.tensor([l * ring for l in leaf_of], device=D, dtype=torch.long)
    cbase = torch.full((n,), base // ratio, device=D, dtype=torch.long)

    # Zero-copy compressed attention: stock _sparse_attn_part on LIVE decoded keys + tf_tree_attn_tail_comp + stock merge!
    live_decoded = decode_e2m1_e4m3(live, scale)
    sp = 8
    hb = 16
    groups_h = heads // hb
    pm = torch.empty((n * groups_h * sp * hb,), dtype=torch.float32, device=D)
    pl = torch.empty_like(pm)
    po = torch.empty((n * groups_h * sp * hb * hd,), dtype=torch.float32, device=D)
    output = torch.empty_like(qrows)
    nblk = window // 32 + (width + 31) // 32
    kernels._sparse_attn_part[(n, groups_h, sp)](
        qrows, view.flatten(0, 1), zeros[:1], live_decoded, live_decoded, hist_picks, positions,
        pm, pl, po, sinks, output, hd ** -0.5, ring, width, wbase, cbase,
        H=heads, HD=hd, HB=hb, WIN=window, BN=32, RING=True, HAS_COMP=True, PACKED=False,
        SPLITS=sp, NBLK=nblk, FINAL=False, HAS_BASE=True, num_warps=4, num_stages=1, WPF=False,
    )
    driver.run("attn_tail_comp", (n, groups_h, 1), (256, 1, 1), qrows, staged, staged_scale, tail_nodes, tail_counts, pm, pl, po, heads, float(hd ** -0.5))
    kernels._sparse_attn_merge[(n, groups_h)](pm, pl, po, sinks, output, H=heads, HD=hd, HB=hb, SPLITS=sp, num_warps=8)

    # Also test fused inverse RoPE + suh merge (_sparse_attn_merge_rot2)
    angles = torch.arange((last + 1) * 32, device=D).reshape(-1, 32).float() * 0.013
    suh = torch.randn((heads, hd), device=D).half()
    xh = torch.empty_like(qrows, dtype=torch.half)
    rotated = torch.empty_like(qrows)
    kernels._sparse_attn_merge_rot2[(n, heads)](
        pm, pl, po, sinks, rotated, angles.cos(), angles.sin(), positions, suh, xh, n,
        H=heads, HD=hd, HB=hb, SPLITS=sp, RD=64, GH=heads, num_warps=4, DISCARD=False,
    )

    error = 0.0
    quantization_floor = 0.0
    for r, path in enumerate(paths):
        logical = list(range(max(0, pos[r] - window + 1), pos[r] + 1))
        expected = torch.stack([history[slot * ring + p % ring] if p < q0 else tree[(q0 + path[p - q0]) % ring] for p in logical])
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
                visible.append(decode_e2m1_e4m3(staged[path[p - q0]], staged_scale[path[p - q0]]))
        exact = torch.cat([expected, torch.stack(visible)]).double() if visible else expected.double()

        # Verify against exact FP64 reference
        scores = qrows[r].double() @ exact.T / math.sqrt(hd)
        weights = torch.softmax(torch.cat([scores, sinks[:, None].double()], 1), 1)[:, :-1]
        target = weights @ exact
        error = max(error, float((output[r].double() - target).abs().max()))
        quantization_floor = max(quantization_floor, float((target.bfloat16().double() - target).abs().max()))

        # Verify rotated + xh match serial stock Triton sparse_attn within BF16 tolerance
        serial_ring = history[slot * ring : (slot + 1) * ring].clone()
        for d_i, node in enumerate(path):
            serial_ring[(q0 + d_i) % ring] = tree[(q0 + node) % ring]
        serial_comp = live_decoded.clone()
        for d_i, node in enumerate(path):
            if (q0 + d_i + 1) % ratio == 0:
                serial_comp[(base + q0 + d_i) // ratio] = decode_e2m1_e4m3(staged[node], staged_scale[node])
        linear_xh = torch.empty_like(xh[:1])
        serial_rot = kernels.sparse_attn(
            q=qrows[r : r + 1], wsrc=serial_ring, comp=serial_comp, idx=picks[r : r + 1],
            wbase=zeros[:1], cbase=zeros[:1] + base // ratio, ring_rows=ring,
            scale=hd ** -0.5, window=window, ring=True, wlo=zeros[:1], pos=positions[r : r + 1], sink=sinks,
            rot=(angles.cos(), angles.sin(), 64, suh, linear_xh, heads),
        )
        assert float((rotated[r].float() - serial_rot[0].float()).abs().max()) <= 4e-3
        assert float((xh[r].float() - linear_xh[0].float()).abs().max()) <= 1e-2

    # Verify tf_tree_pairs & tf_tree_commit
    width = 128
    old_k = byte_data(2 * raw, 4 * width)
    old_s = byte_data(2 * raw, 4 * width)
    new_k = byte_data(n, 4 * width)
    new_s = byte_data(n, 4 * width)
    out_k = byte_data(2 * n, 4 * width)
    out_s = byte_data(2 * n, 4 * width)
    driver.run("pairs", (n, 1, 1), (256, 1, 1), old_k, old_s, new_k, new_s, out_k, out_s, rows, width, raw, ring)
    for r, p in enumerate(pos):
        for j in range(2):
            want = p // 2 * 2 + j
            node = r if want == p else parents[r] if want < p else -1
            for old, new, out in ((old_k, new_k, out_k), (old_s, new_s, out_s)):
                assert torch.equal(out[2 * r + j], new[node] if node >= 0 else old[slot * raw + want % raw])

    path = max(paths, key=len)
    for count in range(1, len(path) + 1):
        chosen = path[:count]
        descriptors = []
        buffers = []
        for kind in (0, 0, 1, 1, 2, 2, 3, 3, 4):
            words = 7 if kind != 4 else 19
            src = byte_data(ring if kind == 0 else n, 4 * words)
            dst = byte_data(2 * ring + base + last + 4, 4 * words)
            ref = dst.clone()
            for j, r in enumerate(chosen):
                p = q0 + j
                target = [slot * ring + p % ring, slot * raw + p % raw, base + p, (base + p) // 2 if p % 2 else (base + last + 32) // 2 - 1, j][kind]
                ref[target] = src[(q0 + r) % ring if kind == 0 else r]
            descriptors += [src.data_ptr(), dst.data_ptr(), words | (kind << 32)]
            buffers.append((src, dst, ref))
        planes = torch.tensor(descriptors, dtype=torch.long, device=D)
        c = Commit(q0, slot, base, base + last + 32, ring, raw, count, (I * 6)(*chosen))
        driver.run("commit", (len(buffers), 1, 1), (256, 1, 1), planes, c)
        for _, dst, ref in buffers:
            assert torch.equal(dst, ref)
    return error, quantization_floor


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
    lse_err = test_gpu_tree_builder(driver)
    idx_err = test_zero_copy_indexer(driver, kernels)
    topologies = [[-1, 0, 1, 2, 3, 4], [-1, 0, 0, 1, 2, 3, 4], [-1, 0, 1, 0, 3, 2, 1, 5, 7], [-1, 0, 0, 1, 0, 3, 2, 6, 5, 1, 8, 2]]
    values = [topology(driver, kernels, p, q, ratio, bank) for p in topologies for q in (0, 143) for ratio in (1, 2) for bank in (0, 1)]
    worst, floor = map(max, zip(*values))
    print(
        torch.cuda.get_device_name(),
        f"5 GPU tree-builder configs + 7 zero-copy indexer modes (max_err={idx_err:.2e}) +",
        f"{len(values)} zero-copy attention cases: max_abs={worst:.6f} (FP64->BF16 floor={floor:.6f}), TP2 LSE err={lse_err:.2e}",
        flush=True,
    )
    assert worst <= 2.0 * floor and worst <= 2e-3, "absolute BF16 vs unrounded FP64 gate (within 2x BF16 quantization floor)"


if __name__ == "__main__":
    main()
