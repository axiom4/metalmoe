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
// the key (fkey) of the k-th largest of A[x_off .. x_off + n) by radix select, 8 bits a pass; the same on every thread
static uint kth_key(device const float *A, constant AMX &p, uint k, threadgroup atomic_uint *hist, threadgroup uint *sh,
                    uint tid, uint ntid) {
    uint pre = 0, mask = 0;
    for (int s = 24; s >= 0; s -= 8) {
        for (uint b = tid; b < 256; b += ntid) atomic_store_explicit(&hist[b], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < p.n; i += ntid) {
            uint key = fkey(as_type<uint>(A[p.x_off + i]));
            if ((key & mask) == pre) atomic_fetch_add_explicit(&hist[(key >> s) & 255], 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {   // the digit holding the k-th largest, from the top
            uint b = 255, c;
            while ((c = atomic_load_explicit(&hist[b], memory_order_relaxed)) < k && b > 0) k -= c, b--;
            sh[0] = pre | b << s; sh[1] = k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pre = sh[0]; k = sh[1]; mask |= 255u << s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return pre;
}

// greedy pick on the GPU (MTP verify: the next block's tokens without a CPU round trip); ties keep the lowest index
kernel void argmax_row(device const float *A [[buffer(0)]], device int *I [[buffer(1)]], constant AMX &p [[buffer(2)]],
                       uint tid [[thread_index_in_threadgroup]], uint ntid [[threads_per_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float bv[32], mx, top[TOPP_MAX], th; threadgroup uint bi[32], sh[2]; threadgroup atomic_uint hist[256];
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
    uint kk = p.top_k && p.top_k < p.n ? p.top_k : p.n;
    if (p.top_p < 1) kk = min(kk, (uint)TOPP_MAX);
    if (p.inv_temp > 0 && (kk < p.n || p.top_p < 1)) {   // top-k, then top-p over those, as metalmoe_sample
        uint t = kth_key(A, p, kk, hist, sh, tid, ntid);
        if (p.top_p >= 1) lo = max(lo, as_type<float>(fkey_inv(t)) * p.inv_temp);
        else {
            // the kk largest, in descending order: those above t (fewer than kk), then ties
            for (uint i = tid; i < TOPP_MAX; i += ntid) top[i] = -INFINITY;
            if (tid == 0) atomic_store_explicit(&hist[0], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int tie = 0; tie < 2; tie++) {
                for (uint i = tid; i < p.n; i += ntid) {
                    float x = A[p.x_off + i]; uint key = fkey(as_type<uint>(x));
                    if (tie ? key != t : key <= t) continue;
                    uint s = atomic_fetch_add_explicit(&hist[0], 1, memory_order_relaxed);
                    if (s < kk) top[s] = x;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint w = 2; w <= TOPP_MAX; w <<= 1)   // bitonic sort, descending
                for (uint j = w >> 1; j > 0; j >>= 1) {
                    for (uint i = tid; i < TOPP_MAX; i += ntid) {
                        uint l = i ^ j; float a = top[i], b = top[l];
                        if (l > i && ((i & w) == 0 ? a < b : a > b)) top[i] = b, top[l] = a;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            if (tid == 0) {   // the smallest prefix holding top_p of the mass, sequential as on the CPU
                float y0 = top[0] * p.inv_temp, z = 0, c = 0, y = y0;
                for (uint i = 0; i < kk; i++) z += exp_p(top[i] * p.inv_temp - y0);
                for (uint i = 0; i < kk; i++) { y = top[i] * p.inv_temp; c += exp_p(y - y0); if (c >= p.top_p * z) break; }
                th = y;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            lo = max(lo, th);
        }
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
