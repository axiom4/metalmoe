// ---------------------------------------------------------------- MoE
// per token (threadgroup t): softmax over the router logits, top-K, renormalised weights
kernel void router_topk(device float *A [[buffer(0)]], device int *I [[buffer(1)]], constant MOE &p [[buffer(2)]],
                        device atomic_uint *mg [[buffer(3)]], device atomic_uint *ecnt [[buffer(4)]],
                        uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32], shv[32];
    threadgroup int shi[32];
    float l = tid < p.NE ? A[p.lg_off + t * p.NE + tid] : -INFINITY;
    float mx = tg_max(l, sh, tid, TG);
    float e = tid < p.NE ? exp(l - mx) : 0;
    float pr = e / tg_sum(e, sh, tid, TG), wsum = 0, last = 0;
    bool taken = false;
    for (uint k = 0; k < p.K; k++) {
        float v = taken ? -1.0f : pr;
        float best = simd_max(v);
        int bi = simd_min((v == best) ? int(tid) : 0x7fffffff);   // lowest index among ties
        if ((tid & 31) == 0) { shv[tid >> 5] = best; shi[tid >> 5] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bv = -2.0f; int bidx = 0x7fffffff;
        for (uint i = 0; i < TG / 32; i++) if (shv[i] > bv || (shv[i] == bv && shi[i] < bidx)) { bv = shv[i]; bidx = shi[i]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) == bidx) taken = true;
        if (tid == k) { I[p.ids_off + t * p.K + k] = bidx; A[p.w_off + t * p.K + k] = bv; }
        wsum += bv;
        last = bv;
    }
    if (p.mg_pos != ~0u) {   // margin to the best expert left out (near zero: f32 order can flip the pick), route signature
        device atomic_uint *r = mg + 2 * (p.mg_pos + t);
        float next = tg_max(taken ? -1.0f : pr, sh, tid, TG);
        if (tid == 0) atomic_fetch_min_explicit(r, as_type<uint>(max(last - next, 0.0f)), memory_order_relaxed);
        if (taken) {
            atomic_fetch_xor_explicit(r + 1, route_hash(p.layer, tid), memory_order_relaxed);
            atomic_fetch_add_explicit(&ecnt[p.layer * p.NE + tid], 1, memory_order_relaxed);   // usage statistics
        }
    }
    if (tid < p.K) A[p.w_off + t * p.K + tid] /= max(wsum, 6.103515625e-5f);
}
// threadgroup e (1024 threads): the entries v (token * K + slot) routed to expert e, in order; ordered compaction
kernel void moe_lists(device int *I [[buffer(0)]], constant MOE &p [[buffer(1)]], uint e [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup int sh[32];
    int base = 0;
    for (uint v0 = 0; v0 < p.T * p.K; v0 += 1024) {
        uint v = v0 + tid;
        int f = v < p.T * p.K && I[p.ids_off + v] == int(e);
        int pre = simd_prefix_exclusive_sum(f), tot = simd_sum(f);
        if (lane == 0) sh[sg] = tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int before = 0, all = 0;
        for (uint i = 0; i < 32; i++) { all += sh[i]; if (i < sg) before += sh[i]; }
        if (f) I[p.list_off + e * p.list_stride + base + before + pre] = v;
        base += all;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) I[p.cnt_off + e] = base;
}
// one threadgroup of NE (<= 1024) threads: offs[e] = sum of earlier counts; prow[offs[e] + c] = list entry c of expert e
kernel void moe_offs(device int *I [[buffer(0)]], constant MOE &p [[buffer(1)]], constant uint &offs_off [[buffer(2)]],
                     constant uint &prow_off [[buffer(3)]], uint e [[thread_position_in_threadgroup]]) {
    threadgroup int sh[1024];
    int n = e < p.NE ? I[p.cnt_off + e] : 0;
    sh[e] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 1; s < p.NE; s <<= 1) {
        int v = e >= s ? sh[e - s] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh[e] += v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (e >= p.NE) return;
    int o = sh[e] - n;
    I[offs_off + e] = o;
    for (int c = 0; c < n; c++) I[prow_off + o + c] = I[p.list_off + e * p.list_stride + c];
}
kernel void swiglu(device float *A [[buffer(0)]], constant MOE &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n_ab) return;
    A[p.a_off + i] = silu(A[p.a_off + i]) * A[p.b_off + i];
}
// out[t] = sum_k w[t][k] eo[t*K + k] + sigmoid(sg[t]) * shared[t]
kernel void moe_sum(device float *A [[buffer(0)]], constant MOE &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.T * p.E) return;
    uint t = i / p.E, c = i % p.E;
    float a = 0;
    for (uint k = 0; k < p.K; k++) a += A[p.w_off + t * p.K + k] * A[p.eo_off + (t * p.K + k) * p.E + c];
    A[p.out_off + i] = a + sigm(A[p.sg_off + t]) * A[p.sh_off + i];
}
