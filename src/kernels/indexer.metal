// ---------------------------------------------------------------- QSA indexer
// Pool j = cells [kpool*j, kpool*j + kpool). Its key: mean of the raw indexer keys, RMS norm, rope at the position of cell kpool*j.
// A token scores its visible pools by sum_h relu(q_h . key_j) / sqrt(D) and attends the top top_pools plus its tail.
static inline void rope_tg(threadgroup float *x, uint tid, device const uint4 *mp, uint pos, uint n_rot, float base) {
    uint h = n_rot / 2;
    if (tid < h) {
        float th = mrope_pos(mp, pos, tid) * pow(base, -2.0f * tid / n_rot), c = cos(th), sn = sin(th), a = x[tid], b = x[tid + h];
        x[tid] = a * c - b * sn; x[tid + h] = a * sn + b * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
// threadgroup g: token g / (NH + 1); head < NH: norm + rope the indexer query in place; head NH: store the raw key
kernel void idx_prep(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], device float *kr [[buffer(2)]],
                     constant IDX &p [[buffer(3)]], device const uint4 *mp [[buffer(5)]],
                     uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32], x[256];
    uint t = g / (p.NH + 1), h = g % (p.NH + 1), pos = p.pos0 + t;
    if (h == p.NH) { kr[(ulong)pos * p.D + tid] = A[p.kr_off + t * p.D + tid]; return; }
    device float *q = A + p.q_off + (t * p.NH + h) * p.D;
    float v = q[tid];
    x[tid] = v * rsqrt(tg_sum(v * v, sh, tid, p.D) / p.D + p.eps) * S[p.qn_off + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rope_tg(x, tid, mp, pos, p.n_rot, p.base);
    q[tid] = x[tid];
}
// threadgroup g: pool j_lo + g, completed by this block
kernel void idx_pool(device const float *S [[buffer(1)]], device const float *kr [[buffer(2)]], constant IDX &p [[buffer(3)]],
                     device float *kp [[buffer(4)]], device const uint4 *mp [[buffer(5)]], uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32], x[256];
    uint j = p.j_lo + g;
    float v = 0;
    for (uint m = 0; m < p.kpool; m++) v += kr[((ulong)j * p.kpool + m) * p.D + tid];
    v /= p.kpool;
    x[tid] = v * rsqrt(tg_sum(v * v, sh, tid, p.D) / p.D + p.eps) * S[p.kn_off + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rope_tg(x, tid, mp, j * p.kpool, p.n_rot, p.base);
    kp[(ulong)j * p.D + tid] = x[tid];
}
// threadgroup t (1024 threads): when the token sees more than top_pools pools, score them and set the bits of the top ones.
// Scores are >= 0, so their bit patterns order like the values: radix-select the top_pools-th largest, keep everything
// above it and the first ties in pool order. The bits go straight into the token's row of sel (nw words, any context).
kernel void idx_select(device const float *A [[buffer(0)]], device const float *kp [[buffer(1)]], device float *sc [[buffer(2)]],
                       constant IDX &p [[buffer(3)]], device atomic_uint *sel [[buffer(4)]],
                       uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float q[1024];
    threadgroup uint cnt[32];
    uint nv = (p.pos0 + t + 1) / p.kpool;
    if (nv <= p.top_pools) return;
    uint QD = p.NH * p.D;
    device atomic_uint *bits = sel + (ulong)t * p.nw;
    for (uint i = tid; i < QD; i += 1024) q[i] = A[p.q_off + t * QD + i];
    for (uint i = tid; i < (nv + 31) / 32; i += 1024) atomic_store_explicit(&bits[i], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    device float *s = sc + (ulong)t * p.sc_stride;
    float scale = rsqrt((float)p.D);
    for (uint j = tid; j < nv; j += 1024) {
        device const float4 *k = (device const float4 *)(kp + (ulong)j * p.D);
        float tot = 0;
        for (uint h = 0; h < p.NH; h++) {
            threadgroup const float4 *qq = (threadgroup const float4 *)(q + h * p.D);
            float d = 0;
            for (uint i = 0; i < p.D / 4; i++) d += dot(qq[i], k[i]);
            tot += max(d, 0.0f);
        }
        s[j] = tot * scale;
    }
    threadgroup_barrier(mem_flags::mem_device);
    // count of scores >= c (or > c when gt), over the whole threadgroup
    auto count = [&](uint c, bool gt) {
        uint n = 0;
        for (uint j = tid; j < nv; j += 1024) { uint b = as_type<uint>(s[j]); n += gt ? b > c : b >= c; }
        n = simd_sum(n);
        if (lane == 0) cnt[sg] = n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint all = 0;
        for (uint i = 0; i < 32; i++) all += cnt[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return all;
    };
    uint thr = 0;
    for (int b = 31; b >= 0; b--) { uint c = thr | (1u << b); if (count(c, false) >= p.top_pools) thr = c; }
    uint need = p.top_pools - count(thr, true), taken = 0;   // ties at thr to keep, first in pool order
    for (uint j0 = 0; j0 < nv; j0 += 1024) {
        uint j = j0 + tid, b = j < nv ? as_type<uint>(s[j]) : 0;
        uint tie = j < nv && b == thr;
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
