// The hyper-connection norm/mix/combine around every block.
// ---------------------------------------------------------------- norms and hyper-connections
// row r = t * H + s of res: optionally the previous block's hc_combine first (res += blk[t] * 2 sigmoid(inject[t][s])),
// then xn = res / rms(res) * g[s]
kernel void hc_norm(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant HC &p [[buffer(2)]],
                    uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    uint t = r / p.H, s = r % p.H;
    device float *x = A + p.res_off + r * p.E, *y = A + p.xn_off + r * p.E;
    device const float *g = S + p.g_off + s * p.E, *blk = A + p.blk_off + t * p.E;
    float c = p.comb ? 2.0f * sigm(A[p.inj_off + t * p.H + s]) : 0, ss = 0;
    for (uint i = tid; i < p.E; i += TG) {
        float v = x[i];
        if (p.comb) { v += blk[i] * c; x[i] = v; }
        ss += v * v;
    }
    float k = rsqrt(tg_sum(ss, sh, tid, TG) / p.E + p.eps);
    for (uint i = tid; i < p.E; i += TG) y[i] = x[i] * k * g[i];
}

// lo[t] /= H; first LR -> silu, rest -> inject[t]
kernel void hc_lo(device float *A [[buffer(0)]], constant HC &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.T * p.n_lo) return;
    uint t = i / p.n_lo, j = i % p.n_lo;
    float v = A[p.lo_off + i] / p.H;
    if (j < p.LR) A[p.lo_off + i] = silu(v); else A[p.inj_off + t * p.H + j - p.LR] = v;
}
// out[t][i] = mean_s xn[t][s][i] * sigmoid(gate[t][s][i])
kernel void hc_out(device float *A [[buffer(0)]], constant HC &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.T * p.E) return;
    uint t = i / p.E, k = i % p.E, b = t * p.H * p.E + k;
    float a = 0;
    for (uint s = 0; s < p.H; s++) a += A[p.xn_off + b + s * p.E] * sigm(A[p.gate_off + b + s * p.E]);
    A[p.out_off + i] = a / p.H;
}
// res[t][s][i] += blk[t][i] * 2 sigmoid(inject[t][s])
kernel void hc_combine(device float *A [[buffer(0)]], constant HC &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint HD = p.H * p.E;
    if (i >= p.T * HD) return;
    uint t = i / HD, s = (i % HD) / p.E;
    A[p.res_off + i] += A[p.blk_off + t * p.E + i % p.E] * 2.0f * sigm(A[p.inj_off + t * p.H + s]);
}
// METALMOE_ABLATE: blk[t] -= s B (Bᵀ blk[t]), B [E][abl_k] in S at abl_off; one threadgroup of TG per token
kernel void ablate(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant HC &p [[buffer(2)]],
                   uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    device float *y = A + p.blk_off + t * p.E;
    device const float *B = S + p.abl_off;
    float c[8];
    for (uint j = 0; j < p.abl_k; j++) {
        float d = 0;
        for (uint i = tid; i < p.E; i += TG) d += B[i * p.abl_k + j] * y[i];
        c[j] = tg_sum(d, sh, tid, TG) * p.abl_s;
    }
    for (uint i = tid; i < p.E; i += TG) {
        float v = 0;
        for (uint j = 0; j < p.abl_k; j++) v += B[i * p.abl_k + j] * c[j];
        y[i] -= v;
    }
}
