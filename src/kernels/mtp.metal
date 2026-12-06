// Multi-token prediction (nextn layer) input: token embedding rows on the GPU, and the per-stream concat for eh_proj.
// ---------------------------------------------------------------- MTP input
// one thread per 32-element chunk: e[t][c*32 ..] = dequant(token_embd row I[tok_off + t])
kernel void embed_q8_0(device const uchar *W [[buffer(0)]], device float *A [[buffer(1)]], device const int *I [[buffer(2)]],
                       constant MTPP &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    uint nc = p.E / 32, t = i / nc, c = i % nc;
    if (t >= p.T) return;
    device const uchar *b = W + p.w_off + (ulong)I[p.tok_off + t] * p.row_bytes + c * 34;
    float d = float(*(device const half *)b);
    device const char *q = (device const char *)(b + 2);
    device float *y = A + p.e_off + t * p.E + c * 32;
    for (int j = 0; j < 32; j++) y[j] = d * q[j];
}
// cat[t][s][0..E) = en[t], cat[t][s][E..2E) = hn[t][s]
kernel void mtp_concat(device float *A [[buffer(0)]], constant MTPP &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint E2 = 2 * p.E, r = i / E2, k = i % E2, t = r / p.H;
    if (t >= p.T) return;
    A[p.cat_off + i] = k < p.E ? A[p.en_off + t * p.E + k] : A[p.hn_off + r * p.E + k - p.E];
}
// greedy pick on the GPU (MTP verify: the next block's tokens without a CPU round trip); ties keep the lowest index
kernel void argmax_row(device const float *A [[buffer(0)]], device int *I [[buffer(1)]], constant AMX &p [[buffer(2)]],
                       uint tid [[thread_index_in_threadgroup]], uint ntid [[threads_per_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float bv[32], mx; threadgroup uint bi[32];
    float v = -INFINITY, lo = -INFINITY; uint k = 0;
    if (p.inv_temp > 0 && p.cut > -INFINITY) {   // min-p: the largest logit first
        for (uint i = tid; i < p.n; i += ntid) v = max(v, A[p.x_off + i]);
        v = simd_max(v);
        if (lane == 0) bv[sg] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) { for (uint s = 1; s < ntid / 32; s++) v = max(v, bv[s]); mx = v; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lo = mx * p.inv_temp + p.cut; v = -INFINITY;
    }
    for (uint i = tid; i < p.n; i += ntid) {
        float x = A[p.x_off + i];
        if (p.inv_temp > 0) { x *= p.inv_temp; if (x < lo) continue; x += gumbel_noise(p.s0, p.s1, p.pos, i); }
        if (x > v) { v = x; k = i; }
    }
    for (uint o = 16; o > 0; o >>= 1) {
        float ov = simd_shuffle_xor(v, o); uint ok = simd_shuffle_xor(k, o);
        if (ov > v || (ov == v && ok < k)) { v = ov; k = ok; }
    }
    if (lane == 0) { bv[sg] = v; bi[sg] = k; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint s = 1; s < ntid / 32; s++) if (bv[s] > v || (bv[s] == v && bi[s] < k)) { v = bv[s]; k = bi[s]; }
        I[p.out_off] = (int)k;
    }
}
