// ---------------------------------------------------------------- Gated DeltaNet
// causal depthwise conv over [state(K-1); x(0..T)], silu; state rows oldest first. One thread per channel, tokens in order.
kernel void ssm_conv(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], device float *st [[buffer(2)]],
                     constant LIN &p [[buffer(3)]], device float *ck [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    if (c >= p.C) return;
    device const float *w = S + p.w_off + c * p.K;
    float h[8];
    for (uint k = 0; k + 1 < p.K; k++) h[k] = st[k * p.C + c];
    for (uint t = 0; t < p.T; t++) {
        float x = A[p.x_off + t * p.QZ + c], a = w[p.K - 1] * x;
        for (uint k = 0; k + 1 < p.K; k++) a += w[k] * h[k];
        for (uint k = 0; k + 2 < p.K; k++) h[k] = h[k + 1];
        h[p.K - 2] = x;
        A[p.out_off + t * p.C + c] = silu(a);
        if (t < p.ckpt) for (uint k = 0; k + 1 < p.K; k++) ck[(t * (p.K - 1) + k) * p.C + c] = h[k];
    }
    for (uint k = 0; k + 1 < p.K; k++) st[k * p.C + c] = h[k];
}
// l2-normalise the q and k heads of every token: threadgroup g = token g / (2 HK), head g % (2 HK)
kernel void l2_heads(device float *A [[buffer(0)]], constant LIN &p [[buffer(1)]],
                     uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    uint t = g / (2 * p.HK), h = g % (2 * p.HK);
    device float *x = A + p.out_off + t * p.C + h * p.Dk;
    float v = x[tid];
    x[tid] = v * rsqrt(tg_sum(v * v, sh, tid, p.Dk) + p.eps);
}
// One threadgroup of 4*Dk threads per value head. Row j of the state lives in registers, split over 4 lanes
// (32 columns each); tokens in order; then the gated RMS norm of the head output.
// q and k come raw from ssm_conv: l2-normalised here as l2_heads does (same sum order), one dispatch fewer per layer.
kernel void delta_rule(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], device float *state [[buffer(2)]],
                       constant LIN &p [[buffer(3)]], device float *ck [[buffer(4)]],
                       uint hv [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32], qk[256], ss2[8];
    uint Dk = p.Dk, hk = hv % p.HK, VD = Dk * p.HV, j = tid >> 2, part = tid & 3, c0 = part * (Dk / 4), nt = 4 * Dk;
    device float *row = state + (hv * Dk + j) * Dk + c0;
    float r[32];
    for (uint i = 0; i < Dk / 4; i++) r[i] = row[i];
    float dtb = S[p.dtb_off + hv], aa = S[p.a_off + hv], nw = S[p.nw_off + j], scale = rsqrt((float)Dk);
    for (uint t = 0; t < p.T; t++) {
        device const float *q = A + p.out_off + t * p.C + hk * Dk, *k = q + p.HK * Dk;
        float v = 0;
        if (tid < 2 * Dk) {   // qk = [q | k]; simdgroups 0..Dk/32-1 hold q, the next ones k
            v = tid < Dk ? q[tid] : k[tid - Dk];
            float s2 = simd_sum(v * v);
            if ((tid & 31) == 0) ss2[tid >> 5] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 2 * Dk) {
            float s2 = 0;
            for (uint i = 0; i < Dk / 32; i++) s2 += ss2[(tid < Dk ? 0 : Dk / 32) + i];
            qk[tid] = v * rsqrt(s2 + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float beta = sigm(A[p.ba_off + t * 2 * p.HV + hv]);
        float x = A[p.ba_off + t * 2 * p.HV + p.HV + hv] + dtb;
        float decay = exp((x > 20.0f ? x : log(1.0f + exp(x))) * aa);
        float s = 0;
        for (uint i = 0; i < Dk / 4; i++) { r[i] *= decay; s += r[i] * qk[Dk + c0 + i]; }
        s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2);
        float d = (A[p.out_off + t * p.C + 2 * p.HK * Dk + hv * Dk + j] - s) * beta, o = 0;
        for (uint i = 0; i < Dk / 4; i++) { r[i] += qk[Dk + c0 + i] * d; o += r[i] * qk[c0 + i]; }
        o += simd_shuffle_xor(o, 1); o += simd_shuffle_xor(o, 2);
        o *= scale;
        float ss = tg_sum(part == 0 ? o * o : 0, sh, tid, nt);   // also fences qk before the next token overwrites it
        if (part == 0)
            A[p.o_off + t * VD + hv * Dk + j] = o * rsqrt(ss / Dk + p.eps) * nw * sigm(A[p.z_off + t * p.QZ + hv * Dk + j]);
        if (t < p.ckpt) for (uint i = 0; i < Dk / 4; i++) ck[((ulong)(t * p.HV + hv) * Dk + j) * Dk + c0 + i] = r[i];
    }
    for (uint i = 0; i < Dk / 4; i++) row[i] = r[i];
}

// ---------------------------------------------------------------- chunked gated delta rule (prefill, tensor units)
// Chunks of GC tokens; per chunk, with g = inclusive prefix sum of log decay and S the Dk x Dv state at chunk start:
//   T = (I + strict_tril(beta_t k_t.k_s e^{g_t - g_s}))^-1,  W = T diag(beta e^g) K,  U = T diag(beta) V
//   V' = U - W S,  O = (diag(e^g) Q S + tril(Q K^T e^{g_t - g_s}) V') / sqrt(Dk),  S = e^{g_L} S + K^T diag(e^{g_L - g}) V'
// gdn_prep (all chunks in parallel) builds W, U, Aqk, g; gdn_chunk walks the chunks per (head, NV state columns); gdn_norm.
// All operands stay f32: the state recurrence runs over the whole context. Requires Dk = Dv = 128.
#define GC 64
#define GNV 32
typedef tensor<device float, dextents<int32_t, 2>, tensor_inline> dtens;
typedef tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> ttens;
kernel void gdn_prep(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant LIN &p [[buffer(3)]],
                     uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    threadgroup float a[GC * GC], gam[GC], bet[GC], sh[2];
    uint Dk = p.Dk, hv = g % p.HV, c0 = (g / p.HV) * GC, L = min((uint)GC, p.T - c0), hk = hv % p.HK;
    if (tid < GC) {
        float lg = 0, b = 0;
        if (tid < L) {
            uint t = c0 + tid;
            b = sigm(A[p.ba_off + t * 2 * p.HV + hv]);
            float x = A[p.ba_off + t * 2 * p.HV + p.HV + hv] + S[p.dtb_off + hv];
            lg = (x > 20.0f ? x : log(1.0f + exp(x))) * S[p.a_off + hv];
        }
        float ps = simd_prefix_inclusive_sum(lg);
        if (lane == 31) sh[sg] = ps;
        bet[tid] = b; gam[tid] = ps;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 32 && tid < GC) gam[tid] += sh[0];
    device float *base = A + p.out_off + (ulong)c0 * p.C;
    dtens tQ(base + hk * Dk, dextents<int32_t, 2>(Dk, L), array<int32_t, 2>({1, (int)p.C}));
    dtens tK(base + (p.HK + hk) * Dk, dextents<int32_t, 2>(Dk, L), array<int32_t, 2>({1, (int)p.C}));
    dtens tV(base + 2 * p.HK * Dk + hv * Dk, dextents<int32_t, 2>(Dk, L), array<int32_t, 2>({1, (int)p.C}));
    ttens tA(a, dextents<int32_t, 2>(L, L), array<int32_t, 2>({1, GC}));
    constexpr auto dQK = matmul2d_descriptor(GC, GC, 128, false, true, false);
    constexpr auto dTX = matmul2d_descriptor(GC, 128, GC, false, false, false);
    matmul2d<dQK, execution_simdgroups<4>> opQK;
    matmul2d<dTX, execution_simdgroups<4>> opTX;
    opQK.run(tK, tK, tA);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint x = tid; x < GC * GC; x += 128) {
        uint t = x / GC, s = x % GC;
        a[x] = s < t && t < L ? -bet[t] * a[x] * exp(gam[t] - gam[s]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 1; i < L; i++) {   // forward substitution: row i += row i (original) x rows < i (already inverted)
        float v = 0;
        if (tid < i) { v = a[i * GC + tid]; for (uint mm = tid + 1; mm < i; mm++) v += a[i * GC + mm] * a[mm * GC + tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < i) a[i * GC + tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint x = tid; x < GC * GC; x += 128) { uint t = x / GC, s = x % GC; a[x] = (a[x] + (s == t ? 1.0f : 0.0f)) * bet[s]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dtens tU(A + p.u_s + ((ulong)hv * p.T + c0) * Dk, dextents<int32_t, 2>(Dk, L), array<int32_t, 2>({1, (int)Dk}));
    dtens tW(A + p.w_s + ((ulong)hv * p.T + c0) * Dk, dextents<int32_t, 2>(Dk, L), array<int32_t, 2>({1, (int)Dk}));
    opTX.run(tA, tV, tU);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint x = tid; x < GC * GC; x += 128) a[x] *= exp(gam[x % GC]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    opTX.run(tA, tK, tW);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    opQK.run(tQ, tK, tA);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = rsqrt((float)Dk);
    for (uint x = tid; x < L * GC; x += 128) {
        uint t = x / GC, s = x % GC;
        A[p.aq_s + ((ulong)hv * p.T + c0 + t) * GC + s] = s <= t ? a[x] * exp(gam[t] - gam[s]) * scale : 0.0f;
    }
    if (tid < L) A[p.g_s + (ulong)hv * p.T + c0 + tid] = gam[tid];
}
kernel void gdn_chunk(device float *A [[buffer(0)]], device float *state [[buffer(2)]], constant LIN &p [[buffer(3)]],
                      uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    threadgroup float st[128 * GNV], vn[GC * GNV], gam[GC];
    uint Dk = p.Dk, hv = g / (Dk / GNV), j0 = (g % (Dk / GNV)) * GNV, hk = hv % p.HK, VD = Dk * p.HV;
    float scale = rsqrt((float)Dk);
    for (uint x = tid; x < Dk * GNV; x += 128) st[x] = state[((ulong)hv * Dk + j0 + x % GNV) * Dk + x / GNV];   // st[i][j]
    ttens tS(st, dextents<int32_t, 2>(GNV, Dk));
    constexpr auto dWS = matmul2d_descriptor(GC, GNV, 128, false, false, false);
    constexpr auto dAV = matmul2d_descriptor(GC, GNV, GC, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dKV = matmul2d_descriptor(128, GNV, GC, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dWS, execution_simdgroups<4>> opWS;
    matmul2d<dAV, execution_simdgroups<4>> opAV;
    matmul2d<dKV, execution_simdgroups<4>> opKV;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c0 = 0; c0 < p.T; c0 += GC) {
        uint L = min((uint)GC, p.T - c0);
        if (tid < L) gam[tid] = A[p.g_s + (ulong)hv * p.T + c0 + tid];
        device float *base = A + p.out_off + (ulong)c0 * p.C;
        dtens tQ(base + hk * Dk, dextents<int32_t, 2>(Dk, L), array<int32_t, 2>({1, (int)p.C}));
        dtens tK(base + (p.HK + hk) * Dk, dextents<int32_t, 2>(Dk, L), array<int32_t, 2>({1, (int)p.C}));
        dtens tW(A + p.w_s + ((ulong)hv * p.T + c0) * Dk, dextents<int32_t, 2>(Dk, L), array<int32_t, 2>({1, (int)Dk}));
        dtens tAq(A + p.aq_s + ((ulong)hv * p.T + c0) * GC, dextents<int32_t, 2>(L, L), array<int32_t, 2>({1, GC}));
        dtens tO(A + p.o_off + (ulong)c0 * VD + hv * Dk + j0, dextents<int32_t, 2>(GNV, L), array<int32_t, 2>({1, (int)VD}));
        ttens tV(vn, dextents<int32_t, 2>(GNV, L));
        opWS.run(tW, tS, tV);                                                    // vn = W S
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint x = tid; x < L * GNV; x += 128)                                // vn = U - W S
            vn[x] = A[p.u_s + ((ulong)hv * p.T + c0 + x / GNV) * Dk + j0 + x % GNV] - vn[x];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto cO = opWS.get_destination_cooperative_tensor<dtens, ttens, float>();
        opWS.run(tQ, tS, cO);                                                    // O = diag(e^g) Q S / sqrt(Dk)
        for (uint16_t i = 0; i < cO.get_capacity(); i++)
            if (cO.is_valid_element(i)) cO[i] *= exp(gam[cO.get_multidimensional_index(i)[1]]) * scale;
        cO.store(tO);
        threadgroup_barrier(mem_flags::mem_device);
        opAV.run(tAq, tV, tO);                                                   // O += Aqk vn
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        float gl = gam[L - 1];
        for (uint x = tid; x < L * GNV; x += 128) vn[x] *= exp(gl - gam[x / GNV]);
        for (uint x = tid; x < Dk * GNV; x += 128) st[x] *= exp(gl);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        opKV.run(tK, tV, tS);                                                    // S = e^gL S + K^T diag(e^{gL-g}) vn
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint x = tid; x < Dk * GNV; x += 128) state[((ulong)hv * Dk + j0 + x % GNV) * Dk + x / GNV] = st[x];
}
// gated RMS norm of each head output: threadgroup g = token g / HV, head g % HV
kernel void gdn_norm(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant LIN &p [[buffer(3)]],
                     uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    uint t = g / p.HV, hv = g % p.HV, VD = p.Dk * p.HV;
    device float *o = A + p.o_off + (ulong)t * VD + hv * p.Dk + tid;
    float v = *o, ss = tg_sum(v * v, sh, tid, p.Dk);
    *o = v * rsqrt(ss / p.Dk + p.eps) * S[p.nw_off + tid] * sigm(A[p.z_off + (ulong)t * p.QZ + hv * p.Dk + tid]);
}
