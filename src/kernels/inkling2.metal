// ---------------------------------------------------------------- Inkling 2 (host: src/inkling2_metal.m)
// Same math as the CPU reference src/inkling2.c, over a block of T tokens. A: activations, S: small f32 weights.

// K/V cache record per (cell, kv head): D == 128 int8, then 4 half scales, one per 32 dims (host: kv_row)
#define IKR 136

// y[t] = x[t] / rms(x[t]) * g; threadgroup t (in place when y == x)
kernel void ink_rms(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant IRMS &p [[buffer(2)]],
                    uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    device const float *x = A + p.x_off + t * p.xs;
    device float *y = A + p.y_off + t * p.ys;
    float ss = 0;
    for (uint i = tid; i < p.n; i += TG) ss += x[i] * x[i];
    float k = rsqrt(tg_sum(ss, sh, tid, TG) / p.n + p.eps);
    for (uint i = tid; i < p.n; i += TG) y[i] = x[i] * k * (p.g_off == ~0u ? 1.0f : S[p.g_off + i]);
}

// attention over depth, threadgroup (t, j): softmax over the stored normalized states and norm(cur) of their dot with
// query j / sqrt(E), then their weighted sum
kernel void ink_mix(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant IMIX &p [[buffer(2)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    uint t = tg.x, E = p.E;
    device const float *q = S + p.q_off + min(tg.y, p.nq - 1) * E, *cur = A + p.cur_off + t * E;
    float ss = 0;
    for (uint i = tid; i < E; i += TG) ss += cur[i] * cur[i];
    float kc = rsqrt(tg_sum(ss, sh, tid, TG) / E + 1e-6f), sc[INK_MAXB + 1], mx = -INFINITY;
    for (uint s = 0; s <= p.nb; s++) {
        device const float *st = s < p.nb ? A + p.blk[s] + t * E : cur;
        float d = 0;
        for (uint i = tid; i < E; i += TG) d += st[i] * q[i];
        sc[s] = tg_sum(d, sh, tid, TG) * (s < p.nb ? 1.0f : kc) * rsqrt(float(E));
        mx = max(mx, sc[s]);
    }
    float sum = 0;
    for (uint s = 0; s <= p.nb; s++) { sc[s] = exp(sc[s] - mx); sum += sc[s]; }
    device float *o = A + p.out_off + tg.y * p.out_js + t * E;
    for (uint i = tid; i < E; i += TG) {
        float v = cur[i] * kc * sc[p.nb];
        for (uint s = 0; s < p.nb; s++) v += sc[s] * A[p.blk[s] + t * E + i];
        o[i] = v / sum;
    }
}

// loop control: x = x - tanh(forget) x + tanh(gain) msg
kernel void ink_ctrl(device float *A [[buffer(0)]], constant ICTL &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.T * p.E) return;
    float x = A[p.x_off + i];
    A[p.x_off + i] = x - tanh(A[p.fg_off + i]) * x + tanh(A[p.gain_off + i]) * A[p.m_off + i];
}

// causal short conv with residual, in place over x [T][C]; thread c runs the block's tokens in order.
// History st [(K-1)][C], oldest first, holds raw inputs; dyn [T][heads][K] (lag 0 = this token).
kernel void ink_conv(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], device float *st [[buffer(2)]],
                     constant ICONV &p [[buffer(3)]], device float *lg [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    if (c >= p.C) return;
    uint K = p.K, h = c / (p.C / p.heads);
    bool dyn = p.dyn_off != ~0u, log = p.log_off != ~0u;
    float hist[8], w[8];
    for (uint k = 0; k + 1 < K; k++) hist[k] = st[p.st_off + k * p.C + c];
    if (log) {
        for (uint k = 0; k + 1 < K; k++) lg[p.log_off + k * p.C + c] = hist[k];
        for (uint t = 0; t < p.T; t++) lg[p.log_off + (K - 1 + t) * p.C + c] = A[p.x_off + t * p.C + c];
    }
    for (uint k = 0; k < K; k++) w[k] = S[p.w_off + c * K + k];
    float sc = rsqrt(float((dyn ? 2 : 1) * K + 1));
    for (uint t = 0; t < p.T; t++) {
        device float *x = A + p.x_off + t * p.C;
        float xv = x[c], s = xv * w[K - 1];
        for (uint k = 0; k + 1 < K; k++) s += hist[k] * w[k];
        if (dyn) {
            device const float *dy = A + p.dyn_off + (t * p.heads + h) * K;
            s += xv * dy[0];
            for (uint lag = 1; lag < K; lag++) s += hist[K - 1 - lag] * dy[lag];
        }
        x[c] = (xv + s) * sc;
        for (uint k = 0; k + 2 < K; k++) hist[k] = hist[k + 1];
        hist[K - 2] = xv;
    }
    for (uint k = 0; k + 1 < K; k++) st[p.st_off + k * p.C + c] = hist[k];
}

// threadgroup (head, t), one simdgroup. Query heads: q and r scaled per channel, L2-clipped, times tau (full layers).
// Also q as half into qh [kv head][t][q head of the group][D] for ink_fa.
// KV heads (head >= H): k L2-clipped, v RMS-normed, both into the cache cell of the position as int8 (IKR).
kernel void ink_qk(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], device char *kc [[buffer(2)]],
                   device char *vc [[buffer(3)]], constant IATT &p [[buffer(4)]], device half *qhb [[buffer(5)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint h = tg.x, t = tg.y, D = p.D, pos = p.pos0 + t;
    if (h < p.H) {
        float tau = p.log_tau ? 1.0f + p.alpha * log(max(1.0f, (pos + 1.0f) / p.log_floor)) : 1.0f;
        device float *q = A + p.q_off + (t * p.H + h) * D, *r = A + p.r_off + (t * p.H + h) * p.R;
        float ss = 0, rr = 0;
        for (uint i = lane; i < D; i += 32) { q[i] *= S[p.qc_off + h * D + i]; ss += q[i] * q[i]; }
        for (uint i = lane; i < p.R; i += 32) { r[i] *= S[p.rc_off + h * p.R + i]; rr += r[i] * r[i]; }
        float kq = p.qk_clip / max(sqrt(simd_sum(ss)), p.qk_clip) * tau, kr = p.rel_t / max(sqrt(simd_sum(rr)), p.rel_t) * tau;
        uint G = p.H / p.KV;
        device half *qh = qhb + ((ulong)((h / G) * p.T + t) * G + h % G) * D;
        for (uint i = lane; i < D; i += 32) { q[i] *= kq; qh[i] = half(q[i]); }
        for (uint i = lane; i < p.R; i += 32) r[i] *= kr;
        return;
    }
    h -= p.H;
    device const float *k = A + p.k_off + (t * p.KV + h) * D, *v = A + p.v_off + (t * p.KV + h) * D;
    float kk = 0, vv = 0;
    for (uint i = lane; i < D; i += 32) { kk += k[i] * k[i]; vv += v[i] * v[i]; }
    float sk = p.qk_clip / max(sqrt(simd_sum(kk)), p.qk_clip), sv = rsqrt(simd_sum(vv) / D + p.eps);
    ulong rec = ((ulong)(pos % p.cells) * p.KV + h) * IKR;
    for (uint i = 0; i < 4; i++)
        for (uint c = 0; c < 2; c++) {
            device char *q8 = (c ? vc : kc) + rec;
            float x = c ? v[lane + 32 * i] * sv : k[lane + 32 * i] * sk;
            half hs = half(simd_max(abs(x)) / 127.0f);
            q8[lane + 32 * i] = hs > 0 ? char(clamp(rint(x / float(hs)), -127.0f, 127.0f)) : 0;
            if (lane == 0) ((device half *)(q8 + 128))[i] = hs;
        }
}

// threadgroup (head, IQB tokens), ns simdgroups splitting the keys; each simdgroup runs the block's IQB queries on every
// key it loads, online softmax per query, merged at the end. Logit of key p: q.k / sqrt(D) + rel_bias[dist] . r
// (0 at dist >= ext); the sink is one more logit, sink[h], with a zero value. Output times sigmoid(gate). D <= 128.
// shortcut: no tiling over heads sharing a KV head or over more queries; prefill at long contexts is attention-bound
#define IQB 4
kernel void ink_attn(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], device const char *kc [[buffer(2)]],
                     device const char *vc [[buffer(3)]], constant IATT &p [[buffer(4)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint ns [[simdgroups_per_threadgroup]]) {
    threadgroup float sm[32], sl[32], so[32][128];
    uint h = tg.x, t0 = tg.y * IQB, nq = min(uint(IQB), p.T - t0), D = p.D, nd = D / 32, g = h / (p.H / p.KV);
    uint pos0 = p.pos0 + t0, p0 = p.n_swa && pos0 + 1 > p.n_swa ? pos0 + 1 - p.n_swa : 0;
    float qv[IQB][4], acc[IQB][4], m[IQB], l[IQB], rv[IQB], sc = rsqrt(float(D));
    for (uint j = 0; j < IQB; j++) {
        uint t = t0 + min(j, nq - 1);
        for (uint i = 0; i < 4; i++) { qv[j][i] = i < nd ? A[p.q_off + (t * p.H + h) * D + lane + 32 * i] * sc : 0; acc[j][i] = 0; }
        rv[j] = lane < p.R ? A[p.r_off + (t * p.H + h) * p.R + lane] : 0;
        m[j] = sg == 0 ? A[p.sink_off + t * p.H + h] : -INFINITY; l[j] = sg == 0 ? 1.0f : 0.0f;
    }
    for (uint ps = p0 + sg; ps < pos0 + nq; ps += ns) {
        ulong rec = ((ulong)(ps % p.cells) * p.KV + g) * IKR;
        float kv[4], vv[4];
        float4 ks = float4(*(device const half4 *)(kc + rec + 128)), vs = float4(*(device const half4 *)(vc + rec + 128));
        for (uint i = 0; i < nd; i++) { kv[i] = float(kc[rec + lane + 32 * i]) * ks[i]; vv[i] = float(vc[rec + lane + 32 * i]) * vs[i]; }
        for (uint j = 0; j < IQB; j++) {
            uint pos = pos0 + j, dist = pos - ps;
            if (j >= nq || ps > pos || (p.n_swa && dist >= p.n_swa)) continue;   // uniform over the simdgroup
            float d = dist < p.ext && lane < p.R ? S[p.rb_off + dist * p.R + lane] * rv[j] : 0;
            for (uint i = 0; i < nd; i++) d += qv[j][i] * kv[i];
            d = simd_sum(d);
            float mn = max(m[j], d), c = exp(m[j] - mn), e = exp(d - mn);
            for (uint i = 0; i < nd; i++) acc[j][i] = acc[j][i] * c + e * vv[i];
            l[j] = l[j] * c + e; m[j] = mn;
        }
    }
    for (uint j = 0; j < IQB; j++) {
        if (j >= nq) break;
        if (lane == 0) { sm[sg] = m[j]; sl[sg] = l[j]; }
        for (uint i = 0; i < nd; i++) so[sg][lane + 32 * i] = acc[j][i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < D) {
            float M = -INFINITY, L = 0, o = 0;
            for (uint s = 0; s < ns; s++) M = max(M, sm[s]);
            for (uint s = 0; s < ns; s++) { float c = exp(sm[s] - M); L += sl[s] * c; o += so[s][tid] * c; }
            uint ix = ((t0 + j) * p.H + h) * D + tid;
            A[p.att_off + ix] = o / L * sigm(A[p.gt_off + ix]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Decode (T == 1), split over the keys: threadgroup (kv head g, split s) runs the G <= IDG query heads of g on the
// positions [p0 + s * chunk, +chunk) of the window, each key loaded once for all of them. A simdgroup takes 4 keys at a
// time, 8 lanes each (lane li holds dims 4 li + 32 i, i < 4, and relative dims 2 li, 2 li + 1), so a logit is a 3-step
// reduction; the 4 x simdgroups partials merge into one (m, l, o[D]) per (head, split) at part_off. ink_attn_comb
// merges the splits with the sink (m = sink, l = 1) and applies the gate. D == 128, R <= 16.
// Small blocks (speculative verify): grid z = token t, the splits decode would make at its position (bit-identical
// results), its own partials; nsplit is the last token's count, a split past a token's keys is empty.
#define IDG 3
kernel void ink_attn_dec(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], device const char *kc [[buffer(2)]],
                         device const char *vc [[buffer(3)]], constant IATT &p [[buffer(4)]],
                         uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint ns [[simdgroups_per_threadgroup]]) {
    threadgroup float sm[32], sl[32], so[32][128];
    uint g = tg.x, G = p.H / p.KV, t = tg.z, pos = p.pos0 + t, kq = lane / 8, li = lane % 8, nr = ns * 4, row = sg * 4 + kq;
    uint p0 = p.n_swa && pos + 1 > p.n_swa ? pos + 1 - p.n_swa : 0, range = pos + 1 - p0;
    uint nst = min((range + IDS_KEYS - 1) / IDS_KEYS, uint(IDS_MAX)), chunk = (range + nst - 1) / nst;
    uint a = p0 + tg.y * chunk, e = min(a + chunk, pos + 1);
    device float *part = A + p.part_off + (ulong)t * p.H * p.nsplit * 130;
    if (a >= e) {   // uniform over the threadgroup
        for (uint j = 0; j < G && tid < 130; j++) part[((g * G + j) * p.nsplit + tg.y) * 130 + tid] = tid == 0 ? -INFINITY : 0;
        return;
    }
    float4 qv[IDG][4], acc[IDG][4];
    float2 rv[IDG];
    float m[IDG], l[IDG], sc = rsqrt(128.0f);
    for (uint j = 0; j < IDG; j++) {
        uint h = g * G + min(j, G - 1);
        device const float *q = A + p.q_off + (t * p.H + h) * 128, *r = A + p.r_off + (t * p.H + h) * p.R;
        for (uint i = 0; i < 4; i++) { qv[j][i] = float4(q[4 * li + 32 * i], q[4 * li + 32 * i + 1], q[4 * li + 32 * i + 2], q[4 * li + 32 * i + 3]) * sc; acc[j][i] = 0; }
        rv[j] = float2(2 * li < p.R ? r[2 * li] : 0, 2 * li + 1 < p.R ? r[2 * li + 1] : 0);
        m[j] = -INFINITY; l[j] = 0;
    }
    for (uint ps = a + sg * 4 + kq; ps < e; ps += nr) {   // a lane group whose key is past e idles (no shuffle crosses groups)
        ulong rec = ((ulong)(ps % p.cells) * p.KV + g) * IKR;
        float4 kv[4], vv[4];
        half4 ks = *(device const half4 *)(kc + rec + 128), vs = *(device const half4 *)(vc + rec + 128);
        for (uint i = 0; i < 4; i++) {
            kv[i] = float4(*(device const char4 *)(kc + rec + 4 * li + 32 * i)) * float(ks[i]);
            vv[i] = float4(*(device const char4 *)(vc + rec + 4 * li + 32 * i)) * float(vs[i]);
        }
        uint dist = pos - ps;
        float2 rb = dist < p.ext ? float2(2 * li < p.R ? S[p.rb_off + dist * p.R + 2 * li] : 0, 2 * li + 1 < p.R ? S[p.rb_off + dist * p.R + 2 * li + 1] : 0) : 0;
        for (uint j = 0; j < IDG; j++) {
            if (j >= G) break;
            float d = dot(rb, rv[j]);
            for (uint i = 0; i < 4; i++) d += dot(qv[j][i], kv[i]);
            d += simd_shuffle_xor(d, 1); d += simd_shuffle_xor(d, 2); d += simd_shuffle_xor(d, 4);
            float mn = max(m[j], d), c = exp(m[j] - mn), x = exp(d - mn);
            for (uint i = 0; i < 4; i++) acc[j][i] = acc[j][i] * c + x * vv[i];
            l[j] = l[j] * c + x; m[j] = mn;
        }
    }
    for (uint j = 0; j < G; j++) {
        if (li == 0) { sm[row] = m[j]; sl[row] = l[j]; }
        for (uint i = 0; i < 4; i++) for (uint c = 0; c < 4; c++) so[row][4 * li + 32 * i + c] = acc[j][i][c];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128) {
            float M = -INFINITY, L = 0, o = 0;
            for (uint s = 0; s < nr; s++) M = max(M, sm[s]);   // the split has a key: row 0 saw it
            for (uint s = 0; s < nr; s++) if (sm[s] > -INFINITY) { float c = exp(sm[s] - M); L += sl[s] * c; o += so[s][tid] * c; }
            device float *pt = part + ((g * G + j) * p.nsplit + tg.y) * 130;
            pt[2 + tid] = o;
            if (tid == 0) { pt[0] = M; pt[1] = L; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// threadgroup (head, token)
kernel void ink_attn_comb(device float *A [[buffer(0)]], constant IATT &p [[buffer(1)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint D = p.D, hr = tg.y * p.H + tg.x;   // 128; head row of the token
    device const float *pt = A + p.part_off + hr * p.nsplit * (D + 2);
    float M = A[p.sink_off + hr];
    for (uint s = 0; s < p.nsplit; s++) M = max(M, pt[s * (D + 2)]);
    float L = exp(A[p.sink_off + hr] - M), o = 0;
    for (uint s = 0; s < p.nsplit; s++) { float c = exp(pt[s * (D + 2)] - M); L += pt[s * (D + 2) + 1] * c; o += pt[s * (D + 2) + 2 + tid] * c; }
    A[p.att_off + hr * D + tid] = o / L * sigm(A[p.gt_off + hr * D + tid]);
}

// Flash attention on the tensor units (prefill), after fa_t in attention.kernels. Threadgroup g: kv head g % KV,
// IFA_BQ rows = QT tokens x G q heads, 128 threads. S = Q K^T and O += P V as matmul2d; Q from device memory, the K
// tile dequantized into threadgroup half, then the V tile over it once S is done (32 KB of threadgroup memory: 64-key
// tiles fit only that way); scores + relative bias, online softmax started from the sink (m = sink, l = 1). Thread tid
// owns row tid / 4, columns (tid % 4) * 16 .. +16 of each score tile. Key tiles start at multiples of IFA_BK, so a
// tile never wraps the ring (cells % IFA_BK == 0, checked by the host). D == 128, R <= 16.
#define IFA_BQ 32
#define IFA_BK 64
#define IFA_D 128
// keys [k0, k0 + nk) of kv head kh from the int8 cache c8 into t [key][IFA_D] as half; thread u: (key, 32-dim block)
inline void dequant_tile(device const char *c8, threadgroup half *t, constant IATT &p, uint k0, int nk, uint kh, uint tid) {
    for (uint u = tid; u < IFA_BK * 4; u += 128) {
        uint key = u >> 2, b = u & 3;
        if (key >= (uint)nk) continue;
        device const char *rec = c8 + ((ulong)((k0 + key) % p.cells) * p.KV + kh) * IKR;
        float sc = ((device const half *)(rec + 128))[b];
        for (uint i = 0; i < 8; i++) *(threadgroup half4 *)(t + key * IFA_D + 32 * b + 4 * i) = half4(float4(*(device const char4 *)(rec + 32 * b + 4 * i)) * sc);
    }
}
kernel void ink_fa(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], device const char *kc [[buffer(2)]],
                   device const char *vc [[buffer(3)]], constant IATT &p [[buffer(4)]], device const half *qh [[buffer(5)]],
                   uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    threadgroup float ss[IFA_BQ * IFA_BK], rs[IFA_BQ];
    threadgroup half ps[IFA_BQ * IFA_BK], kt[IFA_BK * IFA_D];
    const int D = IFA_D;
    uint G = p.H / p.KV, QT = IFA_BQ / G, QD = p.H * D;
    uint kh = g % p.KV, t0 = (g / p.KV) * QT, nt = min(QT, p.T - t0), rows = nt * G;
    uint r = tid >> 2, cq = (tid & 3) * (IFA_BK / 4);
    bool rlive = r < rows;
    uint tr = t0 + min(r, rows - 1) / G, hr = kh * G + min(r, rows - 1) % G, pos = p.pos0 + tr;
    uint first = p.pos0 + t0, n_max = first + nt;
    uint k_lo = (p.n_swa && first + 1 > p.n_swa ? first + 1 - p.n_swa : 0) / IFA_BK * IFA_BK;
    float rr[16], scale = rsqrt((float)D);
    for (uint i = 0; i < 16; i++) rr[i] = i < p.R ? A[p.r_off + (tr * p.H + hr) * p.R + i] : 0;
    float m = A[p.sink_off + tr * p.H + hr], l = 1;

    auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)qh + ((ulong)kh * p.T + t0) * G * D,
                                                                        dextents<int32_t, 2>(D, rows));
    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(ss, dextents<int32_t, 2>(IFA_BK, IFA_BQ));
    constexpr auto dS = matmul2d_descriptor(IFA_BQ, IFA_BK, IFA_D, false, true, false);
    constexpr auto dO = matmul2d_descriptor(IFA_BQ, IFA_D, IFA_BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<4>> opS;
    matmul2d<dO, execution_simdgroups<4>> opO;
    typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tg_t;
    auto cO = opO.template get_destination_cooperative_tensor<tg_t, tg_t, float>();
    for (uint16_t i = 0; i < cO.get_capacity(); i++) if (cO.is_valid_element(i)) cO[i] = 0;

    for (uint k0 = k_lo; k0 < n_max; k0 += IFA_BK) {
        int nk = (int)min((uint)IFA_BK, n_max - k0);
        dequant_tile(kc, kt, p, k0, nk, kh, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_t tK(kt, dextents<int32_t, 2>(D, nk), array<int32_t, 2>({1, D}));
        opS.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s[IFA_BK / 4], mx = -INFINITY;
        for (int i = 0; i < IFA_BK / 4; i++) {
            uint c = cq + i, k = k0 + c, dist = pos - k;
            bool vis = rlive && (int)c < nk && k <= pos && (!p.n_swa || dist < p.n_swa);
            float b = 0;
            if (vis && dist < p.ext) { device const float *rb = S + p.rb_off + dist * p.R; for (uint j = 0; j < p.R; j++) b += rb[j] * rr[j]; }
            s[i] = vis ? ss[r * IFA_BK + c] * scale + b : -INFINITY;
            mx = max(mx, s[i]);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1)); mx = max(mx, simd_shuffle_xor(mx, 2));
        float mn = max(m, mx), cr = exp(m - mn), sum = 0;
        for (int i = 0; i < IFA_BK / 4; i++) {
            float pr = s[i] == -INFINITY ? 0.0f : exp(s[i] - mn);
            ps[r * IFA_BK + cq + i] = half(pr); sum += pr;
        }
        sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2);
        l = l * cr + sum; m = mn;
        if ((tid & 3) == 0) rs[r] = cr;
        dequant_tile(vc, kt, p, k0, nk, kh, tid);   // V over K: opS is done with it
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < cO.get_capacity(); i++) if (cO.is_valid_element(i)) cO[i] *= rs[cO.get_multidimensional_index(i)[1]];
        tg_t tP(ps, dextents<int32_t, 2>(nk, IFA_BQ), array<int32_t, 2>({1, IFA_BK}));
        tg_t tV(kt, dextents<int32_t, 2>(D, nk), array<int32_t, 2>({1, D}));
        opO.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if ((tid & 3) == 0) rs[r] = 1.0f / l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < cO.get_capacity(); i++) if (cO.is_valid_element(i)) {
        auto id = cO.get_multidimensional_index(i);
        uint d = id[0], row = id[1];
        if (row >= rows) continue;
        ulong o = (ulong)(t0 + row / G) * QD + (kh * G + row % G) * D + d;
        A[p.att_off + o] = cO[i] * rs[row] * sigm(A[p.gt_off + o]);
    }
}

// threadgroup t: push: blk = norm(cur) (a new residual stream starts), cur = a; else cur += a
kernel void ink_resid(device float *A [[buffer(0)]], constant IRES &p [[buffer(1)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    device float *cur = A + p.cur_off + t * p.E;
    device const float *a = A + p.a_off + t * p.E;
    if (!p.push) { for (uint i = tid; i < p.E; i += TG) cur[i] += a[i]; return; }
    float ss = 0;
    for (uint i = tid; i < p.E; i += TG) ss += cur[i] * cur[i];
    float k = rsqrt(tg_sum(ss, sh, tid, TG) / p.E + 1e-6f);
    device float *b = A + p.blk_off + t * p.E;
    for (uint i = tid; i < p.E; i += TG) { b[i] = cur[i] * k; cur[i] = a[i]; }
}
// Muse Glimmer, threadgroup t: cur += rms(o) * post, then x = rms(cur) * next (S offsets): the end of one sublayer and
// the norm that starts the next, in one dispatch
kernel void glim_post(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant GPOST &p [[buffer(2)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    device float *cur = A + p.cur_off + t * p.E, *x = A + p.x_off + t * p.E;
    device const float *o = A + p.o_off + t * p.E;
    float ss = 0, v[64];   // E <= 64 * TG
    for (uint i = tid; i < p.E; i += TG) ss += o[i] * o[i];
    float k = rsqrt(tg_sum(ss, sh, tid, TG) / p.E + p.post_eps);
    ss = 0;
    for (uint i = tid; i < p.E; i += TG) { float c = cur[i] + o[i] * k * S[p.post_off + i]; cur[i] = c; v[i / TG] = c; ss += c * c; }
    k = rsqrt(tg_sum(ss, sh, tid, TG) / p.E + p.next_eps);
    for (uint i = tid; i < p.E; i += TG) x[i] = v[i / TG] * k * S[p.next_off + i];
}
// cur = a over T * E floats
kernel void ink_copy(device float *A [[buffer(0)]], constant IRES &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < p.T * p.E) A[p.cur_off + i] = A[p.a_off + i];
}

// threadgroup t: probabilities sigmoid(logit), top K by probability + bias (lowest index on ties),
// weights = probability / sum * w_scale
kernel void ink_router(device float *A [[buffer(0)]], device int *I [[buffer(1)]], device const float *S [[buffer(2)]],
                       constant IMOE &p [[buffer(3)]], uint t [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32], shv[32];
    threadgroup int shi[32];
    float pr = tid < p.NE ? sigm(A[p.lg_off + t * p.NE + tid]) : 0;
    float sel = tid < p.NE ? pr + (p.b_off != ~0u ? S[p.b_off + tid] : 0.0f) : -INFINITY;
    int slot = -1;
    for (uint k = 0; k < p.K; k++) {
        float v = slot >= 0 ? -INFINITY : sel, best = simd_max(v);
        int bi = simd_min(v == best ? int(tid) : 0x7fffffff);
        if ((tid & 31) == 0) { shv[tid >> 5] = best; shi[tid >> 5] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bv = -INFINITY; int bidx = 0x7fffffff;
        for (uint i = 0; i < TG / 32; i++) if (shv[i] > bv || (shv[i] == bv && shi[i] < bidx)) { bv = shv[i]; bidx = shi[i]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) == bidx) { slot = k; I[p.ids_off + t * p.K + k] = bidx; }
    }
    float ws = tg_sum(slot >= 0 ? pr : 0.0f, sh, tid, TG);
    if (slot >= 0) A[p.w_off + t * p.K + slot] = pr / (ws + 1e-20f) * p.w_scale;
}
// h = beta tanh(g / beta) sigmoid(g) * lbeta tanh(u / lbeta), [g, u] = gate_up row times the expert's scale
kernel void ink_situ(device float *A [[buffer(0)]], device const int *I [[buffer(1)]], device const float *S [[buffer(2)]],
                     constant IMOE &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.T * p.K * p.FF) return;
    uint v = i / p.FF, j = i % p.FF;
    float s = p.gus_off != ~0u ? S[p.gus_off + I[p.ids_off + v]] : 1.0f;
    float g = A[p.gu_off + v * 2 * p.FF + j] * s, u = A[p.gu_off + v * 2 * p.FF + p.FF + j] * s;
    A[p.h_off + i] = p.beta * precise::tanh(g / p.beta) * sigm(g) * (p.lbeta > 0 ? p.lbeta * precise::tanh(u / p.lbeta) : u);
}
// y[t] = sum_k w[t][k] * down_scale[expert] * eo[t * K + k]
kernel void ink_moe_sum(device float *A [[buffer(0)]], device const int *I [[buffer(1)]], device const float *S [[buffer(2)]],
                        constant IMOE &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.T * p.E) return;
    uint t = i / p.E, c = i % p.E;
    float a = 0;
    for (uint k = 0; k < p.K; k++) {
        uint v = t * p.K + k;
        a += A[p.w_off + v] * (p.ds_off != ~0u ? S[p.ds_off + I[p.ids_off + v]] : 1.0f) * A[p.eo_off + v * p.E + c];
    }
    A[p.y_off + i] = a;
}
