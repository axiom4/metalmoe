// ---------------------------------------------------------------- PLE
// threadgroup g: token g / H, stream g % H. gate = sigmoid(signed sqrt(<norm(key), norm(res)> / sqrt(E))); gated = val * gate
kernel void ple_gate(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant PLE &p [[buffer(2)]],
                     uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    uint E = p.E, t = g / p.H, s = g % p.H, HD = E * p.H, o = t * HD + s * E;
    float kk = 0, rr = 0, kr = 0, vv = 0;
    for (uint i = tid; i < E; i += TG) {
        float k = A[p.key_off + o + i], r = A[p.res_off + o + i], v = A[p.val_off + t * E + i];
        kk += k * k; rr += r * r; kr += k * S[p.wk_off + s * E + i] * r * S[p.wq_off + s * E + i]; vv += v * v;
    }
    kk = tg_sum(kk, sh, tid, TG); rr = tg_sum(rr, sh, tid, TG); kr = tg_sum(kr, sh, tid, TG); vv = tg_sum(vv, sh, tid, TG);
    float d = kr * rsqrt(kk / E + p.eps) * rsqrt(rr / E + p.eps) / sqrt((float)E);
    float gte = sigm(sign(d) * sqrt(max(fabs(d), 1e-6f)));
    float rn = rsqrt(gte * gte * vv / E + p.eps);
    for (uint i = tid; i < E; i += TG) {
        float gv = A[p.val_off + t * E + i] * gte;
        A[p.gated_off + o + i] = gv;
        A[p.nrm_off + o + i] = gv * rn * S[p.wc_off + s * E + i];
    }
}
// dilated causal depthwise conv over the history, silu, residual add; one thread per channel, tokens in order
kernel void ple_conv(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], device float *hist [[buffer(2)]],
                     constant PLE &p [[buffer(3)]], device float *ck [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    uint HD = p.E * p.H;
    if (c >= HD) return;
    device const float *w = S + p.wconv_off + c * p.K;
    float h[16];                                         // history rows, oldest first (hist <= 16)
    for (uint r = 0; r < p.hist; r++) h[r] = hist[(ulong)r * HD + c];
    for (uint t = 0; t < p.T; t++) {
        float x = A[p.nrm_off + t * HD + c], a = w[p.K - 1] * x;
        for (uint k = 0; k + 1 < p.K; k++) a += w[k] * h[p.hist - (p.K - 1 - k) * p.dil];
        for (uint r = 0; r + 1 < p.hist; r++) h[r] = h[r + 1];
        h[p.hist - 1] = x;
        A[p.res_off + t * HD + c] += A[p.gated_off + t * HD + c] + silu(a);
        if (t < p.ckpt) for (uint r = 0; r < p.hist; r++) ck[(ulong)(t * p.hist + r) * HD + c] = h[r];
    }
    for (uint r = 0; r < p.hist; r++) hist[(ulong)r * HD + c] = h[r];
}
