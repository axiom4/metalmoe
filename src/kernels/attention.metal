// ---------------------------------------------------------------- full attention
// QSA: key k is visible to the token at position p when k <= p and either the token sees at most top_pools complete pools
// (dense), or k is in the incomplete tail (k / kpool >= (p + 1) / kpool), or pool k / kpool is in the token's selection.
static inline bool qsa_keep(constant ATT &p, device const uint *srow, uint pos, uint k) {
    uint nv = (pos + 1) / p.kpool, j = k / p.kpool;
    return !p.use_sel || nv <= p.top_pools || j >= nv || ((srow[j >> 5] >> (j & 31)) & 1);
}
// the output gate of element i of att (gate_off ~0u: none)
static inline float att_gate(device const float *A, constant ATT &p, ulong i) { return p.gate_off == ~0u ? 1.0f : sigm(A[p.gate_off + i]); }
// Bits of word w (pools 32w .. 32w+31) for pools j < n.
static inline uint bits_lt(uint w, uint n) { return n <= 32 * w ? 0u : n >= 32 * w + 32 ? ~0u : (1u << (n - 32 * w)) - 1; }
// K/V cache rows [NKV * D] per position: half, or (Q8, METALMOE_KV=q8) q8_0 blocks of 32 values (half scale, 32 int8).
// Element e of key row k; kv_at4: e .. e + 3 (e % 4 == 0, inside one block)
template <bool Q8> static inline half kv_at(device const uchar *c, ulong k, uint e, uint KD) {
    if (!Q8) return ((device const half *)c)[k * KD + e];
    device const uchar *b = c + k * (KD / 32 * 34) + e / 32 * 34;
    return half(float(*(device const half *)b) * float(((device const char *)b)[2 + e % 32]));
}
template <bool Q8> static inline half4 kv_at4(device const uchar *c, ulong k, uint e, uint KD) {
    if (!Q8) return *(device const half4 *)((device const half *)c + k * KD + e);
    device const uchar *b = c + k * (KD / 32 * 34) + e / 32 * 34;
    return half4(float(*(device const half *)b) * float4(*(device const packed_char4 *)(b + 2 + e % 32)));
}
// attn_prep also writes q as half in qh[kv head][t][q head of the group][D] for fa.
// threadgroup g: token g / (NH+NKV); head h < NH: q (norm, rope, split gate); else k head (norm, rope, store) and v store
template <bool Q8>
kernel void attn_prep_t(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], device uchar *kc [[buffer(2)]],
                        device uchar *vc [[buffer(3)]], constant ATT &p [[buffer(4)]], device half *qh [[buffer(5)]],
                        device const uint4 *mp [[buffer(6)]], uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32], x[512];
    uint D = p.D, t = g / (p.NH + p.NKV), h = g % (p.NH + p.NKV), pos = p.pos0 + t;
    bool isq = h < p.NH;
    uint hh = isq ? h : h - p.NH, QD = p.NH * D, KD = p.NKV * D;
    uint qrow = p.q_sep ? t * QD + hh * D : t * 2 * QD + hh * 2 * D;
    float v = isq ? A[p.qf_off + qrow + tid] : A[p.k_off + t * KD + hh * D + tid];
    float s = tg_sum(v * v, sh, tid, D);
    x[tid] = v * rsqrt(s / D + p.eps) * S[(isq ? p.qn_off : p.kn_off) + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_ = p.n_rot / 2;
    if (p.rope_norm) {                                   // GPT-J rope: pairs (2i, 2i + 1), each thread its own pair
        if (tid < half_) {
            float th = float(pos) * pow(p.base, -2.0f * tid / p.n_rot), c = cos(th), sn = sin(th);
            float a = x[2 * tid], b = x[2 * tid + 1];
            x[2 * tid] = a * c - b * sn; x[2 * tid + 1] = a * sn + b * c;
        }
    } else if (tid < half_) {                            // NEOX rope on the first n_rot dims
        float th = mrope_pos(mp, pos, tid) * pow(p.base, -2.0f * tid / p.n_rot), c = cos(th), sn = sin(th);
        float a = x[tid], b = x[tid + half_];
        x[tid] = a * c - b * sn; x[tid + half_] = a * sn + b * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (isq) {
        A[p.q_off + t * QD + hh * D + tid] = x[tid];
        uint G = p.NH / p.NKV;
        qh[(((ulong)(hh / G) * p.T + t) * G + hh % G) * D + tid] = half(x[tid]);
        if (!p.q_sep) A[p.gate_off + t * QD + hh * D + tid] = A[p.qf_off + qrow + D + tid];
    } else {
        uint e = hh * D + tid;
        float kx = x[tid], vx = A[p.v_off + t * KD + e];
        if (!Q8) { ((device half *)kc)[(ulong)pos * KD + e] = half(kx); ((device half *)vc)[(ulong)pos * KD + e] = half(vx); return; }
        // a simdgroup is one block (D threads, D % 32 == 0): scale amax / 127
        ulong o = (ulong)pos * (KD / 32 * 34) + e / 32 * 34;
        float dk = simd_max(abs(kx)) / 127, dv = simd_max(abs(vx)) / 127;
        if (tid % 32 == 0) { *(device half *)(kc + o) = half(dk); *(device half *)(vc + o) = half(dv); }
        ((device char *)kc)[o + 2 + tid % 32] = char(dk > 0 ? rint(kx / dk) : 0);
        ((device char *)vc)[o + 2 + tid % 32] = char(dv > 0 ? rint(vx / dv) : 0);
    }
}
template [[host_name("attn_prep")]] kernel void attn_prep_t<false>(device float *, device const float *, device uchar *, device uchar *,
                                                                   constant ATT &, device half *, device const uint4 *, uint, uint);
template [[host_name("attn_prep_q8")]] kernel void attn_prep_t<true>(device float *, device const float *, device uchar *, device uchar *,
                                                                     constant ATT &, device half *, device const uint4 *, uint, uint);
// Threadgroup g: split g % n_split; of the rest, kv head % NKV, tokens [QT*(rest / NKV), +QT).
// Simdgroup = (token, q head of this kv group). Keys/values stream through threadgroup memory 8 at a time and are
// shared by all QT*G simdgroups; online softmax. Split-K (decode): split s walks only keys [k_lo, k_hi) and, when
// n_split > 1, writes its partial (acc, m, l) for attn_merge.
#define KCH 8
template <bool Q8>
kernel void attn_t(device float *A [[buffer(0)]], device const uchar *kc [[buffer(1)]], device const uchar *vc [[buffer(2)]],
                   constant ATT &p [[buffer(3)]], device const uint *sel [[buffer(5)]], uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint ntid [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float ks[KCH * 256], vs[KCH * 256];
    threadgroup uint kpos[KCH];
    uint D = p.D, G = p.NH / p.NKV, QT = ntid / (32 * G), KD = p.NKV * D, QD = p.NH * D, per = D / 32;
    uint s_id = g % p.n_split, gk = g / p.n_split;
    uint kh = gk % p.NKV, t0 = (gk / p.NKV) * QT, t = t0 + sg / G, h = kh * G + sg % G;
    bool live = t < p.T;
    uint n = p.pos0 + t + 1;                                         // keys visible to this simdgroup
    uint t_last = min(t0 + QT, p.T) - 1, n_max = p.pos0 + t_last + 1;  // keys any simdgroup needs
    // keys per split from n_max alone (not T or pos0): a token gets the same partition, so the same sums, in any block
    // (a T=2 MTP verify matches T=1 bit for bit); splits past its keys stay empty
    // sliding window: keys from the window start of the group's first token (n_swa == 0: from 0)
    uint n0 = p.pos0 + t0 + 1, w0 = p.n_swa && n0 > p.n_swa ? n0 - p.n_swa : 0, nkeys = n_max - w0;
    uint len = (max(p.split_keys, (nkeys + p.split_max - 1) / p.split_max) + KCH - 1) / KCH * KCH;
    uint k_lo = min(w0 + s_id * len, n_max), k_hi = min(k_lo + len, n_max);
    device const uint *srow = sel + min(t, p.T - 1) * p.nw;
    float qv[8], acc[8];
    for (uint i = 0; i < per; i++) { qv[i] = live ? A[p.q_off + t * QD + h * D + lane + 32 * i] : 0; acc[i] = 0; }
    float m = -INFINITY, l = 0, scale = rsqrt((float)D);
    // one chunk of nk keys at positions kpos[0..nk)
    auto chunk = [&](uint nk) {
        for (uint i = tid; i < KCH * D; i += ntid) {
            uint c = i / D, k = c < nk ? kpos[c] : n_max, e = kh * D + i % D;
            ks[i] = k < n_max ? kv_at<Q8>(kc, k, e, KD) : 0; vs[i] = k < n_max ? kv_at<Q8>(vc, k, e, KD) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s[KCH], mc = -INFINITY;
        for (uint j = 0; j < KCH; j++) {
            float a = 0;
            for (uint i = 0; i < per; i++) a += qv[i] * ks[j * D + lane + 32 * i];
            uint k = j < nk ? kpos[j] : n_max;
            s[j] = (k < n && (!p.n_swa || k + p.n_swa >= n) && qsa_keep(p, srow, n - 1, k)) ? simd_sum(a) * scale : -INFINITY;
            mc = max(mc, s[j]);
        }
        float mn = max(m, mc);
        if (mn > -INFINITY) {
            float cr = exp(m - mn);
            l *= cr;
            for (uint i = 0; i < per; i++) acc[i] *= cr;
            for (uint j = 0; j < KCH; j++) {
                float pr = exp(s[j] - mn);
                l += pr;
                for (uint i = 0; i < per; i++) acc[i] += pr * vs[j * D + lane + 32 * i];
            }
            m = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };
    if (!p.use_sel) {
        for (uint k0 = k_lo; k0 < k_hi; k0 += KCH) {
            if (tid < KCH) kpos[tid] = k0 + tid;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            chunk(min((uint)KCH, k_hi - k0));
        }
    } else {   // QSA: walk the union of the pools the threadgroup's tokens attend, KCH / kpool pools per chunk
        // pools of this split: [j_lo, j_hi); k_lo is pool-aligned (kpool divides KCH)
        uint kp = p.kpool, j_lo = k_lo / kp, j_hi = k_hi > k_lo ? (k_hi + kp - 1) / kp : j_lo, per_chunk = KCH / kp, pend[8], np = 0;
        auto flush = [&](uint cnt) {
            if (tid < cnt * kp) kpos[tid] = pend[tid / kp] * kp + tid % kp;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            chunk(cnt * kp);
        };
        for (uint w = j_lo / 32; w < (j_hi + 31) / 32; w++) {
            uint u = 0;
            for (uint i = t0; i <= t_last; i++) {
                uint pos = p.pos0 + i, nv = (pos + 1) / kp, lim = (pos + kp) / kp;
                if (nv <= p.top_pools) u |= bits_lt(w, lim);
                else u |= (sel[(ulong)i * p.nw + w] & bits_lt(w, nv)) | (~bits_lt(w, nv) & bits_lt(w, lim));
            }
            u &= bits_lt(w, j_hi) & ~bits_lt(w, j_lo);
            while (u) {
                pend[np++] = 32 * w + ctz(u); u &= u - 1;
                if (np == per_chunk) { flush(np); np = 0; }
            }
        }
        if (np) flush(np);
    }
    if (!live) return;
    if (p.n_split == 1)
        for (uint i = 0; i < per; i++) {
            uint d = lane + 32 * i;
            A[p.att_off + t * QD + h * D + d] = acc[i] / l * att_gate(A, p, t * QD + h * D + d);
        }
    else {   // partial [t][h][split][D + 2]: acc, then m and l
        device float *o = A + p.part_off + ((ulong)(t * p.NH + h) * p.n_split + s_id) * (D + 2);
        for (uint i = 0; i < per; i++) o[lane + 32 * i] = acc[i];
        if (lane == 0) { o[D] = m; o[D + 1] = l; }
    }
}
#define ATTN(Q8, NAME) template [[host_name(NAME)]] kernel void attn_t<Q8>(device float *, device const uchar *, device const uchar *, \
    constant ATT &, device const uint *, uint, uint, uint, uint, uint);
ATTN(false, "attn") ATTN(true, "attn_q8")
// attn for D = 128, half K/V, no QSA, one token per threadgroup (Muse Glimmer decode, T <= MV_MAX_T): the same
// threadgroups (as QT = 1), splits and partials, but each simdgroup (one q head) reads its keys and values straight from the cache, no barriers.
kernel void attn1(device float *A [[buffer(0)]], device const half4 *kc [[buffer(1)]], device const half4 *vc [[buffer(2)]],
                  constant ATT &p [[buffer(3)]], uint g [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint D = 128;
    uint s_id = g % p.n_split, gk = g / p.n_split, kh = gk % p.NKV, t = gk / p.NKV, KD = p.NKV * D / 4;
    uint h = t * p.NH + kh * (p.NH / p.NKV) + sg;   // q row: token t, head
    uint n = p.pos0 + t + 1, w0 = p.n_swa && n > p.n_swa ? n - p.n_swa : 0;
    uint len = (max(p.split_keys, (n - w0 + p.split_max - 1) / p.split_max) + KCH - 1) / KCH * KCH;   // as attn
    uint k_lo = min(w0 + s_id * len, n), k_hi = min(k_lo + len, n);
    float4 q = *(device const float4 *)(A + p.q_off + h * D + 4 * lane) * rsqrt((float)D), acc = 0;
    float m = -INFINITY, l = 0;
    for (uint k = k_lo; k < k_hi; k++) {
        ulong at = (ulong)k * KD + kh * (D / 4) + lane;
        float s = simd_sum(dot(q, float4(kc[at]))), mn = max(m, s), cr = exp(m - mn), pr = exp(s - mn);
        acc = acc * cr + pr * float4(vc[at]); l = l * cr + pr; m = mn;
    }
    if (p.n_split == 1) {
        device const float4 *gate = (device const float4 *)(A + p.gate_off + h * D + 4 * lane);
        *(device float4 *)(A + p.att_off + h * D + 4 * lane) = acc / l / (1.0f + exp(-*gate));
    } else {
        device float *o = A + p.part_off + ((ulong)h * p.n_split + s_id) * (D + 2);
        *(device packed_float4 *)(o + 4 * lane) = acc;
        if (lane == 0) { o[D] = m; o[D + 1] = l; }
    }
}
// merge the n_split partial softmaxes of attn. Threadgroup g = token g / NH, q head g % NH; thread d = output dim.
kernel void attn_merge(device float *A [[buffer(0)]], constant ATT &p [[buffer(3)]],
                       uint g [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    uint D = p.D, t = g / p.NH, h = g % p.NH;
    device const float *part = A + p.part_off + (ulong)g * p.n_split * (D + 2);
    float M = -INFINITY, o = 0, l = 0;
    for (uint s = 0; s < p.n_split; s++) M = max(M, part[s * (D + 2) + D]);
    for (uint s = 0; s < p.n_split; s++) {   // empty splits have m = -inf: weight 0
        device const float *q = part + s * (D + 2);
        float w = exp(q[D] - M);
        o += w * q[d]; l += w * q[D + 1];
    }
    ulong i = (ulong)t * p.NH * D + h * D + d;
    A[p.att_off + i] = o / l * att_gate(A, p, i);
}

// Flash attention on the tensor units (prefill). Threadgroup g: kv head kh = g % NKV, FA_BQ rows = QT tokens x G q heads.
// S = Q K^T and O += P V run as matmul2d with Q, K, V read straight from device memory; online softmax in threadgroup memory.
// Thread tid owns row tid / 4, columns (tid % 4) * 8 .. +8 of each FA_BQ x FA_BK score tile.
#define FA_BQ 32
#define FA_BK 32
// SP = false: every key up to the last token of the group, K/V tiles read straight from the cache.
// SP = true (QSA past top_k): only the pools any of the group's tokens selected (or sees densely, or has in its tail),
// 32 keys per tile (8 pools of 4), their K then V rows gathered into threadgroup memory; each row still masks its own selection.
// Q8: the K/V tiles are gathered (dequantized) into threadgroup memory as in SP.
// D: head dim. n_swa > 0: keys from the window start of the group's first token, each row masks its own window.
template <bool SP, bool Q8, int D>
kernel void fa_t(device float *A [[buffer(0)]], device const uchar *kc [[buffer(1)]], device const uchar *vc [[buffer(2)]],
                 constant ATT &p [[buffer(3)]], device const half *qh [[buffer(4)]], device const uint *sel [[buffer(5)]],
                 uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    threadgroup float ss[FA_BQ * FA_BK], rs[FA_BQ];
    threadgroup half ps[FA_BQ * FA_BK];
    constexpr bool ST = SP || Q8;   // K/V tiles staged in threadgroup memory
    threadgroup half kv[ST ? FA_BK * D : 4];
    threadgroup uint kpos[FA_BK];
    uint G = p.NH / p.NKV, QT = FA_BQ / G, KD = p.NKV * D, QD = p.NH * D;
    uint kh = g % p.NKV, t0 = (g / p.NKV) * QT, nt = min(QT, p.T - t0), rows = nt * G;
    uint n_max = p.n_key ? p.n_key : p.pos0 + t0 + nt;
    uint r = tid >> 2, cq = (tid & 3) * 8;
    bool rlive = r < rows;
    uint nvis = p.n_key ? p.n_key : p.pos0 + t0 + r / G + 1;
    device const uint *srow = sel + (ulong)min(t0 + r / G, p.T - 1) * p.nw;
    float scale = rsqrt((float)D), m = -INFINITY, l = 0;

    auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>((device half *)qh + ((ulong)kh * p.T + t0) * G * D,
                                                                        dextents<int32_t, 2>(D, rows));
    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(ss, dextents<int32_t, 2>(FA_BK, FA_BQ));
    constexpr auto dS = matmul2d_descriptor(FA_BQ, FA_BK, D % 16 ? static_cast<int>(dynamic_extent) : D, false, true, false);   // a fixed one: a multiple of 16
    constexpr auto dO = matmul2d_descriptor(FA_BQ, D, FA_BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroups<4>> opS;
    matmul2d<dO, execution_simdgroups<4>> opO;
    typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> dev_t;
    typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tg_t;
    typedef metal::conditional_t<ST, tg_t, dev_t> kv_t;
    auto cO = opO.template get_destination_cooperative_tensor<tg_t, kv_t, float>();
    for (uint16_t i = 0; i < cO.get_capacity(); i++) if (cO.is_valid_element(i)) cO[i] = 0;

    // one tile of nk keys at positions kpos[0..nk) (dense: k0 + c)
    auto tile = [&](uint k0, int nk) {
        if (ST) {
            for (uint i = tid; i < (uint)nk * (D / 4); i += 128) {
                uint c = i / (D / 4), q = i % (D / 4), k = SP ? kpos[c] : k0 + c;
                ((threadgroup half4 *)kv)[i] = k < n_max ? kv_at4<Q8>(kc, k, kh * D + 4 * q, KD) : half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_t tK(kv, dextents<int32_t, 2>(D, nk));
            opS.run(tQ, tK, tS);
        } else {
            dev_t tK((device half *)kc + (ulong)k0 * KD + kh * D, dextents<int32_t, 2>(D, nk), array<int32_t, 2>({1, (int)KD}));
            opS.run(tQ, tK, tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s[8], mx = -INFINITY;
        for (int i = 0; i < 8; i++) {
            uint c = cq + i, k = SP ? kpos[c] : k0 + c;
            s[i] = rlive && (int)c < nk && k < nvis && (!p.n_swa || k + p.n_swa >= nvis) && qsa_keep(p, srow, nvis - 1, k) ? ss[r * FA_BK + c] * scale : -INFINITY;
            mx = max(mx, s[i]);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1)); mx = max(mx, simd_shuffle_xor(mx, 2));
        float mn = max(m, mx), cr = mn == -INFINITY ? 1.0f : exp(m - mn), sum = 0;
        for (int i = 0; i < 8; i++) {
            float pr = s[i] == -INFINITY ? 0.0f : exp(s[i] - mn);
            ps[r * FA_BK + cq + i] = half(pr); sum += pr;
        }
        sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2);
        l = l * cr + sum; m = mn;
        if ((tid & 3) == 0) rs[r] = cr;
        if (ST)   // K rows are consumed: the V rows of the same keys take their place
            for (uint i = tid; i < (uint)nk * (D / 4); i += 128) {
                uint c = i / (D / 4), q = i % (D / 4), k = SP ? kpos[c] : k0 + c;
                ((threadgroup half4 *)kv)[i] = k < n_max ? kv_at4<Q8>(vc, k, kh * D + 4 * q, KD) : half4(0);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < cO.get_capacity(); i++) if (cO.is_valid_element(i)) cO[i] *= rs[cO.get_multidimensional_index(i)[1]];
        tg_t tP(ps, dextents<int32_t, 2>(nk, FA_BQ), array<int32_t, 2>({1, FA_BK}));
        if (ST) { tg_t tV(kv, dextents<int32_t, 2>(D, nk)); opO.run(tP, tV, cO); }
        else {
            dev_t tV((device half *)vc + (ulong)k0 * KD + kh * D, dextents<int32_t, 2>(D, nk), array<int32_t, 2>({1, (int)KD}));
            opO.run(tP, tV, cO);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };

    if (!SP) {
        for (uint k0 = p.n_swa && p.pos0 + t0 + 1 > p.n_swa ? p.pos0 + t0 + 1 - p.n_swa : 0; k0 < n_max; k0 += FA_BK) tile(k0, (int)min((uint)FA_BK, n_max - k0));
    } else {
        // union of the pools the group's tokens attend, walked in pool order, 8 pools per tile
        uint kp = p.kpool, npool = (n_max + kp - 1) / kp, pend[FA_BK], np = 0, full = FA_BK / kp;   // pools per tile
        auto flush = [&](uint n) {
            if (tid < n * kp) kpos[tid] = pend[tid / kp] * kp + tid % kp;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tile(0, (int)(n * kp));
        };
        for (uint w = 0; w < (npool + 31) / 32; w++) {
            uint u = 0;
            for (uint i = 0; i < nt; i++) {
                uint pos = p.pos0 + t0 + i, nv = (pos + 1) / kp, lim = (pos + kp) / kp;
                if (nv <= p.top_pools) u |= bits_lt(w, lim);
                else u |= (sel[(ulong)(t0 + i) * p.nw + w] & bits_lt(w, nv)) | (~bits_lt(w, nv) & bits_lt(w, lim));
            }
            while (u) {
                pend[np++] = 32 * w + ctz(u); u &= u - 1;
                if (np == full) { flush(np); np = 0; }
            }
        }
        if (np) flush(np);
    }

    if ((tid & 3) == 0) rs[r] = l > 0 ? 1.0f / l : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < cO.get_capacity(); i++) if (cO.is_valid_element(i)) {
        auto id = cO.get_multidimensional_index(i);
        uint d = id[0], row = id[1];
        if (row >= rows) continue;
        ulong o = (ulong)(t0 + row / G) * QD + (kh * G + row % G) * D + d;
        A[p.att_off + o] = cO[i] * rs[row] * att_gate(A, p, o);
    }
}
#define FA(SP, Q8, D, NAME) template [[host_name(NAME)]] kernel void fa_t<SP, Q8, D>(device float *, device const uchar *, \
    device const uchar *, constant ATT &, device const half *, device const uint *, uint, uint);
FA(false, false, 256, "fa") FA(true, false, 256, "fa_sparse") FA(false, true, 256, "fa_q8") FA(true, true, 256, "fa_sparse_q8")
FA(false, false, 128, "fa_d128") FA(false, false, 64, "fa_d64") FA(false, false, 72, "fa_d72") FA(false, false, 96, "fa_d96")   // the last three: image encoders
