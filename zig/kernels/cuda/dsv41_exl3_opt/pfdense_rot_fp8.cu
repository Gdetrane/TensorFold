// Included in both V4 rotation kernels to preserve the original instruction stream.
    extern __shared__ float sm_row[];
    __shared__ float warp_peaks[8];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nblocks = K >> 7;

    float local_peak = 0.0f;
    for (int b = warp; b < nblocks; b += 8) {
        const int col = b * 128 + lane * 4;
        const uint2 su = *reinterpret_cast<const uint2*>(suh + col);
        const half2 s01 = *reinterpret_cast<const half2*>(&su.x);
        const half2 s23 = *reinterpret_cast<const half2*>(&su.y);
        float v[4];
        const size_t at = size_t(row) * size_t(ldx) + col;
        if (x_dtype == 1) { // bf16
            const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(x) + at);
            const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            v[0] = f01.x * __low2float(s01);
            v[1] = f01.y * __high2float(s01);
            v[2] = f23.x * __low2float(s23);
            v[3] = f23.y * __high2float(s23);
        } else if (x_dtype == 0) { // f16
            const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const half*>(x) + at);
            const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            v[0] = f01.x * __low2float(s01);
            v[1] = f01.y * __high2float(s01);
            v[2] = f23.x * __low2float(s23);
            v[3] = f23.y * __high2float(s23);
        } else { // f32
            const float4 raw = *reinterpret_cast<const float4*>(static_cast<const float*>(x) + at);
            v[0] = raw.x * __low2float(s01);
            v[1] = raw.y * __high2float(s01);
            v[2] = raw.z * __low2float(s23);
            v[3] = raw.w * __high2float(s23);
        }
        tf_exl3::fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] *= tf_exl3::HAD_SCALE;
            local_peak = fmaxf(local_peak, fabsf(v[j]));
        }
        *reinterpret_cast<float4*>(sm_row + col) = make_float4(v[0], v[1], v[2], v[3]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_peak = fmaxf(local_peak, __shfl_xor_sync(0xffffffffu, local_peak, off));
    }
    if (lane == 0) warp_peaks[warp] = local_peak;
    __syncthreads();

    float row_peak = warp_peaks[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) row_peak = fmaxf(row_peak, warp_peaks[w]);
    const float sc = row_peak > 1e-30f ? (row_peak * (1.0f / 448.0f)) : 1.0f;
    const float inv = __frcp_rn(sc);

    uint8_t* dst_fp8 = static_cast<uint8_t*>(xh_buf);
    if (tid == 0) {
        float* x_scales = reinterpret_cast<float*>(dst_fp8 + ((size_t(M) * size_t(K) + 255ull) & ~255ull));
        x_scales[row] = sc;
    }
    for (int b = warp; b < nblocks; b += 8) {
        const int col = b * 128 + lane * 4;
        const float4 v = *reinterpret_cast<const float4*>(sm_row + col);
        const uint16_t p01 = dsv41_pfd::pack2_e4m3_f32(v.x * inv, v.y * inv);
        const uint16_t p23 = dsv41_pfd::pack2_e4m3_f32(v.z * inv, v.w * inv);
        const uint32_t q4 = uint32_t(p01) | (uint32_t(p23) << 16);
        *reinterpret_cast<uint32_t*>(dst_fp8 + size_t(row) * K + col) = q4;
    }
