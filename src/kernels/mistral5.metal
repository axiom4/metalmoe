// ---------------------------------------------------------------- Mistral 5 (host: src/mistral5.m)
// threadgroup t: the pending write of the last sublayer into the residual streams, then the reads the next one starts from
kernel void m5_res(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant M5RES &p [[buffer(2)]],
                   uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    device float *st = A + p.st_off + (ulong)t * 3 * p.E;
    float v[2][32], ss[2] = { 0, 0 };   // E <= 32 * TG
    for (uint i = tid; i < p.E; i += TG) {
        float s[3] = { st[i], st[p.E + i], st[2 * p.E + i] };
        if (p.write) {
            float u = A[p.u_off + t * p.E + i] + (p.u2_off != ~0u ? A[p.u2_off + t * p.E + i] : 0.0f), n[3];
            for (int a = 0; a < 3; a++) n[a] = p.mix[3 * a] * s[0] + p.mix[3 * a + 1] * s[1] + p.mix[3 * a + 2] * s[2] + p.w[a] * u;
            for (int a = 0; a < 3; a++) st[a * p.E + i] = s[a] = n[a];
        }
        for (uint k = 0; k < p.n_rd; k++) {
            float x = p.rd[3 * k] * s[0] + p.rd[3 * k + 1] * s[1] + p.rd[3 * k + 2] * s[2];
            v[k][i / TG] = x; ss[k] += x * x;
        }
    }
    for (uint k = 0; k < p.n_rd; k++) {
        float r = rsqrt(tg_sum(ss[k], sh, tid, TG) / p.E + p.eps);
        for (uint i = tid; i < p.E; i += TG) A[p.out_off[k] + t * p.E + i] = v[k][i / TG] * r * S[p.g_off[k] + i];
    }
}
kernel void m5_ln(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant M5LN &p [[buffer(2)]],
                  uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    device const float *x = A + p.x_off + t * p.n;
    float a = 0;
    for (uint i = tid; i < p.n; i += TG) a += x[i];
    float m = tg_sum(a, sh, tid, TG) / p.n;
    a = 0;
    for (uint i = tid; i < p.n; i += TG) a += (x[i] - m) * (x[i] - m);
    float r = rsqrt(tg_sum(a, sh, tid, TG) / p.n + p.eps);
    for (uint i = tid; i < p.n; i += TG) A[p.y_off + t * p.n + i] = (x[i] - m) * r * S[p.w_off + i] + S[p.b_off + i];
}
kernel void m5_act(device float *A [[buffer(0)]], constant M5ACT &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    float x = max(p.clamp * precise::tanh(A[p.off + i] / p.clamp), 0.0f);
    A[p.off + i] = x * x;
}

// ---------------------------------------------------------------- attention and its indexer
kernel void m5_kv(device const float *A [[buffer(0)]], constant M5KV &p [[buffer(1)]], device half *kc [[buffer(2)]],
                  device half *vc [[buffer(3)]], device half *qh [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i < p.T * p.QD) qh[i] = half(A[p.q_off + i]);
    if (i < p.T * p.D) { ulong o = (ulong)p.pos0 * p.D + i; kc[o] = half(A[p.k_off + i]); vc[o] = half(A[p.v_off + i]); }
}
kernel void m5_ikey(device const float *A [[buffer(0)]], constant M5KV &p [[buffer(1)]], device float *ik [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.T * p.D) ik[(ulong)p.pos0 * p.D + i] = A[p.k_off + i];
}
// The scores of 64 tokens (16 per simdgroup) for the 32 cells from g.x * 32, as uints in the same order (fkey), into the rows
// of sc (token - t0). The keys are read once per 64 tokens: one token at a time, reading them was the whole cost.
kernel void m5_score(device const float *A [[buffer(0)]], device const float *ik [[buffer(1)]], device uint *sc [[buffer(2)]],
                     constant M5SEL &p [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float k[32 * 128], r[4][16 * 32];
    uint c0 = g.x * 32, t0 = g.y * 64 + sg * 16, QD = p.NH * p.D;
    for (uint i = tid; i < 32 * p.D; i += 128) k[i] = c0 + i / p.D < p.n ? ik[(ulong)c0 * p.D + i] : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t0 >= p.nt) return;
    device const float *q = A + p.q_off + (ulong)(p.t0 + t0) * QD, *w = A + p.w_off + (p.t0 + t0) * p.NH;
    float tot[16] = {0};   // this lane's cell, one per token
    for (uint h = 0; h < p.NH; h++) {
        simdgroup_float8x8 acc[2][4], a0, a1, b;
        for (uint i = 0; i < 2; i++) for (uint j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0);
        for (uint d = 0; d < p.D; d += 8) {
            simdgroup_load(a0, q + h * p.D + d, QD);
            simdgroup_load(a1, q + 8 * QD + h * p.D + d, QD);
            for (uint j = 0; j < 4; j++) {
                simdgroup_load(b, k + j * 8 * p.D + d, p.D, 0, true);
                simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
                simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
            }
        }
        for (uint i = 0; i < 2; i++) for (uint j = 0; j < 4; j++) simdgroup_store(acc[i][j], r[sg] + i * 8 * 32 + j * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 16; i++) tot[i] += max(r[sg][i * 32 + lane], 0.0f) * w[i * p.NH + h] * p.scale;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 16 && t0 + i < p.nt; i++) if (c0 + lane < p.n) sc[(ulong)(t0 + i) * p.sc_stride + c0 + lane] = fkey(as_type<uint>(tot[i]));
}
// the same for the few tokens of a decode step, one thread per cell: above, 16 tokens cost as much as one
kernel void m5_score1(device const float *A [[buffer(0)]], device const float4 *ik [[buffer(1)]], device uint *sc [[buffer(2)]],
                      constant M5SEL &p [[buffer(3)]], uint c [[thread_position_in_grid]]) {
    if (c >= p.n) return;
    uint D = p.D / 4;
    for (uint t = 0; t < p.nt; t++) {
        device const float4 *q = (device const float4 *)(A + p.q_off + (ulong)(p.t0 + t) * p.NH * p.D);
        device const float *w = A + p.w_off + (p.t0 + t) * p.NH;
        float a[32] = {0}, tot = 0;   // NH D <= 1024
        for (uint d = 0; d < D; d++) { float4 k = ik[(ulong)c * D + d]; for (uint h = 0; h < p.NH; h++) a[h] += dot(q[h * D + d], k); }
        for (uint h = 0; h < p.NH; h++) tot += max(a[h], 0.0f) * w[h] * p.scale;
        sc[(ulong)t * p.sc_stride + c] = fkey(as_type<uint>(tot));
    }
}
// threadgroup g (1024 threads): token t0 + g keeps its best top cells, as idx_select; the smallest key kept is found 4 bits
// at a time from the counts of each digit
kernel void m5_select(device const uint *sc [[buffer(2)]], constant M5SEL &p [[buffer(3)]], device atomic_uint *sel [[buffer(4)]],
                      uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint4 dig[32][4];
    threadgroup uint cnt[32];
    uint t = p.t0 + g, nv = p.pos0 + t + 1;
    if (nv <= p.top) return;
    device atomic_uint *bits = sel + (ulong)t * p.nw;
    device const uint *s = sc + (ulong)g * p.sc_stride;
    for (uint i = tid; i < (nv + 31) / 32; i += 1024) atomic_store_explicit(&bits[i], 0, memory_order_relaxed);
    uint thr = 0, over = 0;   // over: cells above every key that starts like thr
    for (int b = 28; b >= 0; b -= 4) {
        uint4 h[4] = { 0, 0, 0, 0 };
        for (uint j = tid; j < nv; j += 1024) {
            uint x = s[j] ^ thr, d = s[j] >> b & 15;
            if (b < 28 && x >> (b + 4)) continue;
            for (uint i = 0; i < 4; i++) h[i] += uint4(d == i * 4 + uint4(0, 1, 2, 3));
        }
        for (uint i = 0; i < 4; i++) { h[i] = simd_sum(h[i]); if (lane == 0) dig[sg][i] = h[i]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 4; i++) h[i] = simd_sum(dig[lane][i]);   // 32 simdgroups, one per lane
        uint d = 15;
        for (; d > 0 && over + h[d / 4][d % 4] < p.top; d--) over += h[d / 4][d % 4];
        thr |= d << b;
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    uint need = p.top - over, taken = 0;   // ties at thr to keep, first cells first
    for (uint j0 = 0; j0 < nv; j0 += 1024) {
        uint j = j0 + tid, b = j < nv ? s[j] : 0, tie = j < nv && b == thr;
        uint pre = simd_prefix_exclusive_sum(tie), tot = simd_sum(tie);
        if (lane == 0) cnt[sg] = tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint before = 0, all = 0;
        for (uint i = 0; i < 32; i++) { all += cnt[i]; if (i < sg) before += cnt[i]; }
        if (j < nv && (b > thr || (tie && taken + before + pre < need)))
            atomic_fetch_or_explicit(&bits[j >> 5], 1u << (j & 31), memory_order_relaxed);
        taken += all;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------- MoE
// threadgroup t, NE threads (a multiple of 32, <= 1024)
kernel void m5_router(device float *A [[buffer(0)]], device int *I [[buffer(1)]], device const float *S [[buffer(2)]],
                      constant M5MOE &p [[buffer(3)]], uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32], shv[32];
    threadgroup int shi[32];
    float lg = A[p.lg_off + t * p.NE + tid], pr = sigm(lg), sel = (p.bias_logit ? lg : pr) + S[p.b_off + tid];
    int slot = -1;
    for (uint k = 0; k < p.K; k++) {
        float v = slot >= 0 ? -INFINITY : sel, best = simd_max(v);
        int bi = simd_min(v == best ? int(tid) : 0x7fffffff);
        if ((tid & 31) == 0) { shv[tid >> 5] = best; shi[tid >> 5] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bv = -INFINITY; int bidx = 0x7fffffff;
        for (uint i = 0; i < p.NE / 32; i++) if (shv[i] > bv || (shv[i] == bv && shi[i] < bidx)) { bv = shv[i]; bidx = shi[i]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) == bidx) { slot = k; I[p.ids_off + t * p.K + k] = bidx; }
    }
    float ws = tg_sum(slot >= 0 ? pr : 0.0f, sh, tid, p.NE);
    if (slot >= 0) A[p.w_off + t * p.K + slot] = pr / max(ws, 6.103515625e-5f) * p.scale;
}
kernel void m5_moe_sum(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant M5MOE &p [[buffer(2)]],
                       uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    float v[32], ss = 0;   // L <= 32 * TG
    for (uint i = tid; i < p.L; i += TG) {
        float a = 0;
        for (uint k = 0; k < p.K; k++) a += A[p.w_off + t * p.K + k] * A[p.eo_off + (ulong)(t * p.K + k) * p.L + i];
        v[i / TG] = a; ss += a * a;
    }
    float r = rsqrt(tg_sum(ss, sh, tid, TG) / p.L + p.eps);
    for (uint i = tid; i < p.L; i += TG) A[p.y_off + t * p.L + i] = v[i / TG] * r * S[p.g_off + i];
}

// ---------------------------------------------------------------- Gated DeltaProduct
// threadgroup g = token g / H, head g % H, 128 threads: q and k l2-normalised, everything gathered per head
kernel void m5_gdp_in(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant M5GDP &p [[buffer(2)]],
                      uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    uint t = g / p.H, h = g % p.H;
    device const float *in = A + p.in_off + (ulong)t * p.C;
    float x = in[h * p.D + tid];
    A[p.q_off + ((ulong)h * p.T + t) * p.D + tid] = x * rsqrt(tg_sum(x * x, sh, tid, p.D) + 1e-6f);
    for (uint s = 0; s < M5_R; s++) {
        x = in[p.H * p.D * (1 + s) + h * p.D + tid];
        ulong row = (ulong)h * M5_R * p.T + t * M5_R + s;
        A[p.k_off + row * p.D + tid] = x * rsqrt(tg_sum(x * x, sh, tid, p.D) + 1e-6f);
        if (tid < p.V) A[p.v_off + row * p.V + tid] = in[p.H * p.D * (1 + M5_R) + (s * p.H + h) * p.V + tid];
        if (tid == 0) A[p.be_off + row] = sigm(A[p.bl_off + t * M5_R * p.H + s * p.H + h]);
    }
    if (tid == 0) {
        float a = A[p.al_off + t * p.H + h] + S[p.dtb_off + h];
        float d = (a > 20.0f ? a : log(1.0f + exp(a))) * S[p.a_off + h];
        A[p.g_off + (ulong)h * p.T + t] = p.decay_min < 0 ? clamp(d, p.decay_min, 0.0f) : d;
    }
}
// small T: threadgroup h, 4 V threads; row j of the state [V][D] in registers over 4 lanes; tokens in order
kernel void m5_gdp_rule(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant M5GDP &p [[buffer(2)]],
                        device float *state [[buffer(3)]], device float *ck [[buffer(4)]],
                        uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    uint j = tid >> 2, part = tid & 3, c0 = part * 32;
    device float *row = state + ((ulong)h * p.V + j) * p.D + c0;
    float r[32], scale = rsqrt((float)p.D);
    for (uint i = 0; i < 32; i++) r[i] = row[i];
    for (uint t = 0; t < p.T; t++) {
        float decay = exp(A[p.g_off + h * p.T + t]);
        for (uint i = 0; i < 32; i++) r[i] *= decay;
        for (uint s = 0; s < M5_R; s++) {
            uint st = h * M5_R * p.T + t * M5_R + s;
            device const float *k = A + p.k_off + st * p.D + c0;
            float a = 0;
            for (uint i = 0; i < 32; i++) a += r[i] * k[i];
            a += simd_shuffle_xor(a, 1); a += simd_shuffle_xor(a, 2);
            float d = (A[p.v_off + st * p.V + j] - a) * A[p.be_off + st];
            for (uint i = 0; i < 32; i++) r[i] += k[i] * d;
        }
        device const float *q = A + p.q_off + (h * p.T + t) * p.D + c0;
        float o = 0;
        for (uint i = 0; i < 32; i++) o += r[i] * q[i];
        o += simd_shuffle_xor(o, 1); o += simd_shuffle_xor(o, 2);
        uint at = t * p.H * p.V + h * p.V + j;
        o *= scale * silu(A[p.gate_off + at]);
        float ss = tg_sum(part == 0 ? o * o : 0.0f, sh, tid, 4 * p.V);
        if (part == 0) A[p.o_off + at] = o * rsqrt(ss / p.V + p.eps) * S[p.nw_off + h * p.V + j];
        if (t < p.ckpt) for (uint i = 0; i < 32; i++) ck[((ulong)(t * p.H + h) * p.V + j) * p.D + c0 + i] = r[i];
    }
    for (uint i = 0; i < 32; i++) row[i] = r[i];
}
// Prefill, chunks of M5_CT tokens = n steps: the chunked delta rule of deltanet.metal over the steps, with the log decay
// gam of a step that of its token (it only grows at a token's first step) and one output row per token, which sees the
// steps up to its last. m5_gdp_prep: every chunk and head in parallel; m5_gdp_chunk: chunks in order per (head, 32 state rows)
kernel void m5_gdp_prep(device float *A [[buffer(0)]], constant M5GDP &p [[buffer(2)]],
                        uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint GCS = M5_GC;
    threadgroup float a[M5_GC * M5_GC], gam[M5_GC], bet[M5_GC];
    uint h = g % p.H, c0 = (g / p.H) * M5_CT, L = min((uint)M5_CT, p.T - c0), n = L * M5_R;
    ulong tr = (ulong)h * p.T + c0, sr = tr * M5_R;   // first token row, first step row
    if (tid < 32) {
        float ps = simd_prefix_inclusive_sum(tid < L ? A[p.g_off + tr + tid] : 0.0f);
        for (uint s = 0; s < M5_R; s++) if (tid * M5_R + s < GCS) gam[tid * M5_R + s] = ps;
    }
    if (tid < GCS) bet[tid] = tid < n ? A[p.be_off + sr + tid] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dtens tQ(A + p.q_off + tr * p.D, dextents<int32_t, 2>(p.D, L)), tK(A + p.k_off + sr * p.D, dextents<int32_t, 2>(p.D, n));
    dtens tV(A + p.v_off + sr * p.V, dextents<int32_t, 2>(p.V, n));
    dtens tU(A + p.u_s + sr * p.V, dextents<int32_t, 2>(p.V, n)), tW(A + p.w_s + sr * p.D, dextents<int32_t, 2>(p.D, n));
    ttens tA(a, dextents<int32_t, 2>(n, n), array<int32_t, 2>({1, M5_GC})), tAq(a, dextents<int32_t, 2>(n, L), array<int32_t, 2>({1, M5_GC}));
    constexpr auto dKK = matmul2d_descriptor(M5_GC, M5_GC, 128, false, true, false);
    constexpr auto dQK = matmul2d_descriptor(32, M5_GC, 128, false, true, false);
    constexpr auto dTV = matmul2d_descriptor(M5_GC, 64, M5_GC, false, false, false);
    constexpr auto dTK = matmul2d_descriptor(M5_GC, 128, M5_GC, false, false, false);
    matmul2d<dKK, execution_simdgroups<4>> opKK;
    matmul2d<dQK, execution_simdgroups<4>> opQK;
    matmul2d<dTV, execution_simdgroups<4>> opTV;
    matmul2d<dTK, execution_simdgroups<4>> opTK;
    opKK.run(tK, tK, tA);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint x = tid; x < GCS * GCS; x += 128) {
        uint t = x / GCS, s = x % GCS;
        a[x] = s < t && t < n ? -bet[t] * a[x] * exp(gam[t] - gam[s]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 1; i < n; i++) {   // forward substitution, as gdn_prep
        float v = 0;
        if (tid < i) { v = a[i * GCS + tid]; for (uint m = tid + 1; m < i; m++) v += a[i * GCS + m] * a[m * GCS + tid]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < i) a[i * GCS + tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint x = tid; x < GCS * GCS; x += 128) { uint t = x / GCS, s = x % GCS; a[x] = (a[x] + (s == t ? 1.0f : 0.0f)) * bet[s]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    opTV.run(tA, tV, tU);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint x = tid; x < GCS * GCS; x += 128) if (x % GCS < n) a[x] *= exp(gam[x % GCS]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    opTK.run(tA, tK, tW);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    opQK.run(tQ, tK, tAq);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = rsqrt((float)p.D);
    for (uint x = tid; x < L * GCS; x += 128) {
        uint t = x / GCS, s = x % GCS;
        A[p.aq_s + (tr + t) * GCS + s] = s < (t + 1) * M5_R ? a[x] * exp(gam[t * M5_R] - gam[s]) * scale : 0.0f;
    }
    if (tid < L) A[p.g_off + tr + tid] = gam[tid * M5_R];
}
kernel void m5_gdp_chunk(device float *A [[buffer(0)]], constant M5GDP &p [[buffer(2)]], device float *state [[buffer(3)]],
                         uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    threadgroup float st[128 * GNV], vn[M5_GC * GNV], gam[32];
    uint h = g / (p.V / GNV), j0 = (g % (p.V / GNV)) * GNV, OD = p.H * p.V;
    float scale = rsqrt((float)p.D);
    for (uint x = tid; x < p.D * GNV; x += 128) st[x] = state[((ulong)h * p.V + j0 + x % GNV) * p.D + x / GNV];   // st[i][j]
    ttens tS(st, dextents<int32_t, 2>(GNV, p.D));
    constexpr auto dWS = matmul2d_descriptor(M5_GC, GNV, 128, false, false, false);
    constexpr auto dQS = matmul2d_descriptor(32, GNV, 128, false, false, false);
    constexpr auto dAV = matmul2d_descriptor(32, GNV, M5_GC, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dKV = matmul2d_descriptor(128, GNV, M5_GC, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dWS, execution_simdgroups<4>> opWS;
    matmul2d<dQS, execution_simdgroups<4>> opQS;
    matmul2d<dAV, execution_simdgroups<4>> opAV;
    matmul2d<dKV, execution_simdgroups<4>> opKV;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c0 = 0; c0 < p.T; c0 += M5_CT) {
        uint L = min((uint)M5_CT, p.T - c0), n = L * M5_R;
        ulong tr = (ulong)h * p.T + c0, sr = tr * M5_R;
        if (tid < L) gam[tid] = A[p.g_off + tr + tid];
        dtens tQ(A + p.q_off + tr * p.D, dextents<int32_t, 2>(p.D, L)), tK(A + p.k_off + sr * p.D, dextents<int32_t, 2>(p.D, n));
        dtens tW(A + p.w_s + sr * p.D, dextents<int32_t, 2>(p.D, n));
        dtens tAq(A + p.aq_s + tr * M5_GC, dextents<int32_t, 2>(n, L), array<int32_t, 2>({1, M5_GC}));
        dtens tO(A + p.o_off + (ulong)c0 * OD + h * p.V + j0, dextents<int32_t, 2>(GNV, L), array<int32_t, 2>({1, (int)OD}));
        ttens tV(vn, dextents<int32_t, 2>(GNV, n));
        opWS.run(tW, tS, tV);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint x = tid; x < n * GNV; x += 128) vn[x] = A[p.u_s + (sr + x / GNV) * p.V + j0 + x % GNV] - vn[x];   // U - W S
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto cO = opQS.get_destination_cooperative_tensor<dtens, ttens, float>();
        opQS.run(tQ, tS, cO);                                                    // O = diag(e^g) Q S / sqrt(D)
        for (uint16_t i = 0; i < cO.get_capacity(); i++)
            if (cO.is_valid_element(i)) { uint r = cO.get_multidimensional_index(i)[1]; cO[i] *= r < L ? exp(gam[r]) * scale : 0.0f; }
        cO.store(tO);
        threadgroup_barrier(mem_flags::mem_device);
        opAV.run(tAq, tV, tO);                                                   // O += Aq vn
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        float gl = gam[L - 1];
        for (uint x = tid; x < n * GNV; x += 128) vn[x] *= exp(gl - gam[x / GNV / M5_R]);
        for (uint x = tid; x < p.D * GNV; x += 128) st[x] *= exp(gl);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        opKV.run(tK, tV, tS);                                                    // S = e^gl S + K^T diag(e^{gl - g}) vn
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint x = tid; x < p.D * GNV; x += 128) state[((ulong)h * p.V + j0 + x % GNV) * p.D + x / GNV] = st[x];
}
// the output gate and norm of the chunked path: threadgroup g = token g / H, head g % H, V threads
kernel void m5_gdp_norm(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant M5GDP &p [[buffer(2)]],
                        uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    ulong at = (ulong)g * p.V + tid;
    float o = A[p.o_off + at] * silu(A[p.gate_off + at]);
    A[p.o_off + at] = o * rsqrt(tg_sum(o * o, sh, tid, p.V) / p.V + p.eps) * S[p.nw_off + (g % p.H) * p.V + tid];
}
