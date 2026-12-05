// Included inside both dense kernels to keep the ordered Hadamard and stores identical.
    // Each warp row publishes half its accumulator tiles per round. Divide the
    // n8 Hadamard outputs among the warps assigned to each published m16.
    constexpr int round_tiles = MT / 2;
    static_assert(MT % 2 == 0 && C::WN % round_tiles == 0);
    constexpr int parts = C::WN / round_tiles, n8 = 16 / parts;
    __nv_bfloat16* Et = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* Er = Et + C::EPR * 128;
#pragma unroll
    for (int round = 0; round < 2; ++round) {
#pragma unroll
        for (int mt = 0; mt < round_tiles; ++mt)
#pragma unroll
            for (int j = 0; j < 2 * NT; ++j) {
                const int col = 16 * (wn * NT + (j >> 1)) + 8 * (j & 1) + 2 * t;
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const float* c = &acc[round * round_tiles + mt][j][2 * hh];
                    const __nv_bfloat162 top = __floats2bfloat162_rn(c[0], c[1]);
                    const __nv_bfloat162 rest = __floats2bfloat162_rn(__fsub_rn(c[0], __low2float(top)),
                                                                      __fsub_rn(c[1], __high2float(top)));
                    const int row = (wm * round_tiles + mt) * 16 + g + 8 * hh;
                    const int at = row * 128 + esw(row, col >> 3) * 8 + (col & 7);
                    *reinterpret_cast<__nv_bfloat162*>(Et + at) = top;
                    *reinterpret_cast<__nv_bfloat162*>(Er + at) = rest;
                }
            }
        bar_sync();
        const uint32_t P = had_base(lane);
        const int group = wn / parts, part = wn % parts;
        float y[n8][4] = {};
#pragma unroll
        for (int q = 0; q < 16; ++q) {  // one chain: all top k16 steps, then all residual steps
            const int kb = q & 7;
            const int row = (wm * round_tiles + group) * 16 + (lane & 15);
            uint32_t af[4];
            ldmatrix4(af, (q < 8 ? Et : Er) + row * 128 + esw(row, 2 * kb + (lane >> 4)) * 8);
#pragma unroll
            for (int e = 0; e < n8; ++e) {
                uint32_t hb[2];
                had_frag(P, kb, part * n8 + e, hb);
                mma16816_bf16(y[e], af, hb);
            }
        }
#pragma unroll
        for (int e = 0; e < n8; ++e) {
            const int col = pn * 128 + 8 * (part * n8 + e) + 2 * t;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int row = m0 + (wm * MT + round * round_tiles + group) * 16 + g + 8 * hh;
                if (row < M) store2(a, row, col, y[e][2 * hh], y[e][2 * hh + 1]);
            }
        }
        bar_sync();
    }
