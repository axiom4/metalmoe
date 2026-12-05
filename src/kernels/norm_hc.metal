// RMS norm rows and the hyper-connection mix/combine around every block.
// ---------------------------------------------------------------- norms and hyper-connections
// row r (of n_rows): y = x / rms(x) * g[(r % g_rows) * n]
kernel void rms_rows(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant RMS &p [[buffer(2)]],
                     uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    device float *x = A + p.x_off + r * p.n, *y = A + p.y_off + r * p.n;
    device const float *g = S + p.g_off + (r % p.g_rows) * p.n;
    float s = 0;
    for (uint i = tid; i < p.n; i += TG) s += x[i] * x[i];
    float k = rsqrt(tg_sum(s, sh, tid, TG) / p.n + p.eps);
    for (uint i = tid; i < p.n; i += TG) y[i] = x[i] * k * g[i];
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
