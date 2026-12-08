// ---------------------------------------------------------------- DSpark drafter of Inkling 2 (host: src/inkling2_metal.m)
// Same math as the CPU reference src/ink2_dspark.c. A: the drafter's activations, S: its small f32 weights, KV: its
// context K/V cache in half. The norms are RMS with eps 1e-6, RoPE is NeoX with theta 1e6.

static inline float ds_rope(threadgroup const float *x, uint i, uint D, uint pos) {
    uint j = i % (D / 2);
    float th = float(pos) * precise::pow(1e6f, -2.0f * float(j) / float(D)), c = precise::cos(th), s = precise::sin(th);
    return i < D / 2 ? x[i] * c - x[i + D / 2] * s : x[i - D / 2] * s + x[i] * c;
}

// threadgroup (t, l): the taps of position pos0 + t mixed by row l of softmax(fuse_weight), then RMS-normed
kernel void ds_mix(device const float *tgt [[buffer(0)]], device float *A [[buffer(1)]], device const float *S [[buffer(2)]],
                   constant DSMIX &p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32];
    uint t = tg.x, l = tg.y, E = p.E;
    device float *y = A + (l < DS_NL ? p.out_off[l] + t * E : p.fr_off + ((p.pos0 + t) % p.fr_cells) * E);
    float ss = 0;
    for (uint i = tid; i < E; i += TG) {
        float v = 0;
        for (uint k = 0; k < 4; k++) v += p.mix[l * 4 + k] * tgt[p.tap_off[k] + t * E + i];
        y[i] = v; ss += v * v;
    }
    float s = rsqrt(tg_sum(ss, sh, tid, TG) / E + 1e-6f);
    for (uint i = tid; i < E; i += TG) y[i] = y[i] * s * S[p.g_off[l] + i];
}

// threadgroup (kv head, t, layer), D threads: the context K (norm, RoPE) and V of a position into its cache cell
kernel void ds_kv(device const float *A [[buffer(0)]], device const float *S [[buffer(1)]], device half *KV [[buffer(2)]],
                  constant DSKV &p [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32], x[128];
    uint h = tg.x, t = tg.y, l = tg.z, D = p.D, KD = p.KV * D, pos = p.pos0 + t;
    ulong cell = (ulong)(pos % p.cells[l]) * KD + h * D;
    float k = A[p.k_off[l] + t * KD + h * D + i];
    float s = rsqrt(tg_sum(k * k, sh, i, D) / D + 1e-6f);
    x[i] = k * s * S[p.kn_off[l] + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    KV[p.kc_off[l] + cell + i] = half(ds_rope(x, i, D, pos));
    KV[p.vc_off[l] + cell + i] = half(A[p.v_off[l] + t * KD + h * D + i]);
}

// threadgroup (head, row), D threads: per-head norm and RoPE of the block's q (heads < H) and k, in place
kernel void ds_qk(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant DSQK &p [[buffer(2)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float sh[32], x[128];
    uint h = tg.x, r = tg.y, D = p.D;
    bool q = h < p.H;
    device float *v = q ? A + p.q_off + (r * p.H + h) * D : A + p.k_off + (r * p.KV + h - p.H) * D;
    float a = v[i];
    float s = rsqrt(tg_sum(a * a, sh, i, D) / D + 1e-6f);
    x[i] = a * s * S[(q ? p.qn_off : p.kn_off) + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v[i] = ds_rope(x, i, D, p.pos0 + r);
}

// threadgroup (kv head, split), one simdgroup, 4 dims per lane (D == 128): the DS_NQ queries of the group (row-major:
// query n = row n / G, head n % G of the group) over keys [split * chunk, +chunk) of the nc context keys and R block
// keys, online softmax; partials [kv head][split][query][D + 4]: o, then max and sum
#define DS_NQ 24
kernel void ds_attn(device float *A [[buffer(0)]], device const half *KV [[buffer(1)]], constant DSATT &p [[buffer(2)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float4 qs[DS_NQ * 32];
    uint g = tg.x, sp = tg.y, G = p.H / p.KV, D = p.D, KD = p.KV * D;
    float sc = rsqrt(float(D));
    for (uint n = 0; n < DS_NQ; n++)   // each lane reads back only its own entries: no barrier
        qs[n * 32 + lane] = ((device const float4 *)(A + p.q_off + ((n / G) * p.H + g * G + n % G) * D))[lane] * sc;
    float4 o[DS_NQ]; float m[DS_NQ], l[DS_NQ];
    for (uint n = 0; n < DS_NQ; n++) { o[n] = 0; m[n] = -INFINITY; l[n] = 0; }
    uint j0 = sp * p.chunk, j1 = min(j0 + p.chunk, p.nc + p.R);
    for (uint j = j0; j < j1; j++) {
        float4 k, v;
        if (j < p.nc) {
            ulong c = (ulong)((p.lo + j) % p.cells) * KD + g * D;
            k = float4(((device const half4 *)(KV + p.kc_off + c))[lane]); v = float4(((device const half4 *)(KV + p.vc_off + c))[lane]);
        } else {
            uint r = j - p.nc;
            k = ((device const float4 *)(A + p.k_off + r * KD + g * D))[lane]; v = ((device const float4 *)(A + p.v_off + r * KD + g * D))[lane];
        }
        for (uint n = 0; n < DS_NQ; n++) {
            float s = simd_sum(dot(qs[n * 32 + lane], k)), mn = max(m[n], s), c = exp(m[n] - mn), e = exp(s - mn);
            o[n] = o[n] * c + e * v; l[n] = l[n] * c + e; m[n] = mn;
        }
    }
    device float *pp = A + p.part_off + (ulong)(g * p.nsplit + sp) * DS_NQ * (D + 4);
    for (uint n = 0; n < DS_NQ; n++) {
        ((device float4 *)(pp + n * (D + 4)))[lane] = o[n];
        if (lane == 0) { pp[n * (D + 4) + D] = m[n]; pp[n * (D + 4) + D + 1] = l[n]; }
    }
}
// threadgroup (head, row), D threads: the splits' partials combined into att [row][H * D]
kernel void ds_comb(device float *A [[buffer(0)]], constant DSATT &p [[buffer(1)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    uint h = tg.x, r = tg.y, G = p.H / p.KV, g = h / G, n = r * G + h % G, D = p.D;
    device const float *pp = A + p.part_off + ((ulong)g * p.nsplit * DS_NQ + n) * (D + 4);
    ulong st = DS_NQ * (D + 4);
    float M = -INFINITY, L = 0, o = 0;
    for (uint s = 0; s < p.nsplit; s++) M = max(M, pp[s * st + D]);
    for (uint s = 0; s < p.nsplit; s++) { float w = exp(pp[s * st + D] - M); L += w * pp[s * st + D + 1]; o += w * pp[s * st + i]; }
    A[p.att_off + (r * p.H + h) * D + i] = o / L;
}

// g = silu(g) * u over T * E floats (IRES: cur_off g, a_off u)
kernel void ds_silu(device float *A [[buffer(0)]], constant IRES &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.T * p.E) return;
    float g = A[p.cur_off + i];
    A[p.cur_off + i] = g / (1.0f + exp(-g)) * A[p.a_off + i];
}

// Markov head, step r. ds_joint: joint = [state, w1[previous token], hx row r, frnn of the position before the anchor]
kernel void ds_joint(device float *A [[buffer(0)]], device const int *ids [[buffer(1)]], device const ushort *w1 [[buffer(2)]],
                     constant DSMK &p [[buffer(3)]], uint i [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
    uint R = p.R, E = p.E;
    device float *j = A + p.joint_off;
    if (i < R) { j[i] = A[p.st_off + i]; j[R + i] = as_type<float>(uint(w1[p.w1_off + (ulong)ids[p.r - 1] * R + i]) << 16); }
    for (uint k = i; k < E; k += n) { j[2 * R + k] = A[p.hx_off + p.r * E + k]; j[2 * R + E + k] = A[p.fr_off + k]; }
}
// c = rnn_proj(joint) + b: state = cand + sigmoid(gate) (state - cand), cand = tanh; mk = tanh(third chunk)
kernel void ds_gru(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant DSMK &p [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= p.R) return;
    uint R = p.R;
    device const float *c = A + p.c_off;
    float gt = 1.0f / (1.0f + exp(-(c[i] + S[p.b_off + i]))), cand = precise::tanh(c[R + i] + S[p.b_off + R + i]);
    A[p.st_off + i] = cand + gt * (A[p.st_off + i] - cand);
    A[p.mk_off + i] = precise::tanh(c[2 * R + i] + S[p.b_off + 2 * R + i]);
}
// z = hx row r + hidden_out(mk) + its bias
kernel void ds_z(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant DSMK &p [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
    if (i < p.E) A[p.z_off + i] = A[p.hx_off + p.r * p.E + i] + A[p.hb_off + i] + S[p.hob_off + i];
}
