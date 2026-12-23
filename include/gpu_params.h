// Kernel parameter structs, shared by the host and the Metal kernels so their layouts cannot drift.
// The Makefile pastes this file into the Metal source after src/kernels/common.metal.
// Units: *_off fields are offsets in floats into the activation buffer A (in ints for buffer I, in floats for the
// small-weight buffer S); strides count floats. Activations are token-major: row t of a [T][n] tensor is at off + t*n.
#ifndef GPU_PARAMS_H
#define GPU_PARAMS_H
#ifndef __METAL_VERSION__
#include <stdint.h>
#include <math.h>
#endif

#define MV_MAX_T 8   // up to this many tokens the matvec kernel beats the tiled matmul (M5 Max, Qwen4: T 5 tiled 93 ms, T 4 matvec 28)

// matvec (T <= MV_MAX_T): y[slot][row] = W_e[row] . x[slot]; W_e = W + ids[slot]*e_stride when e_stride != 0 (MoE decode)
// lanes: threads per row, a power of two <= 32 (256 / lanes rows per threadgroup).
// lo_lr != 0: the hyper-connection down projection, hc_lo fused: y / lo_h, then silu on rows < lo_lr, rows >= lo_lr to inj
// n_tok: dense weights (e_stride 0), tokens sharing each weight load; slot s (grid y, MoE) reads x row s / x_div.
typedef struct {
    uint32_t n_in, n_out; uint64_t w_off, e_stride; uint32_t x_off, x_stride, y_off, y_stride, lanes;
    uint32_t lo_lr, lo_h, inj_off, n_tok, x_div;
    uint32_t tbl_off;   // != 0: expert e's weights are slot I[tbl_off + e] (expert cache)
    uint32_t shadow;    // with tbl_off, shadow experts: 1 only experts with a slot (I[tbl_off + e] >= 0), 2 only those
                        // without one, from W at expert e (the low-bit copy)
    int64_t glu_off;    // mvg_*: the up matrix's row is glu_off bytes from the gate's; y = silu(gate . x) * (up . x)
} MV;

// tiled matmul. Columns are tokens, or (use_list, MoE) the entries of expert e's list: entry v -> x row v / x_div, y row v.
// offs_off (mh, list mode): first packed activation row of each expert.
typedef struct {
    uint32_t n_in, n_out; uint64_t w_off, e_stride, row_bytes;
    uint32_t x_off, x_stride, y_off, y_stride, T, use_list, list_off, cnt_off, list_stride, x_div, offs_off;
    uint32_t tbl_off, shadow;   // as in MV
} MM;

// pack_half: X[r] = half(A[x_off + src(r) * x_stride]), src(r) = r (dense) or I[prow_off + r] / x_div (MoE packed rows)
typedef struct { uint32_t n_in, rows, x_off, x_stride, use_list, prow_off, x_div; } PK;

// hyper-connections: E embedding, H streams, LR low-rank width, n_lo rows of the down projection
// g_off: stream norm weights; comb: hc_norm first applies the previous block's hc_combine
// abl_off / abl_k / abl_s: METALMOE_ABLATE basis B [E][abl_k] in S and its strength (ablate)
typedef struct { uint32_t E, H, LR, n_lo, T, xn_off, lo_off, gate_off, inj_off, out_off, res_off, blk_off, g_off, comb, abl_off, abl_k; float eps, abl_s; } HC;

// Gated DeltaNet. C conv channels, K conv width, QZ qkvz row width, Dk head dim, HK key heads, HV value heads.
// w_s, u_s, aq_s, g_s: chunked-path scratch W, U [HV][T][Dk], Aqk [HV][T][64], log-decay prefix [HV][T].
typedef struct {
    uint32_t C, K, QZ, T, x_off, out_off, w_off, Dk, HK, HV, ba_off, z_off, o_off, dtb_off, a_off, nw_off; float eps;
    uint32_t w_s, u_s, aq_s, g_s;
    uint32_t ckpt;   // also save the recurrent state after each token t < ckpt, slot t of buffer 4, for a rollback (verify)
} LIN;

// full attention. D head dim, NH q heads, NKV kv heads; rope on the first n_rot dims.
// QSA (use_sel): kpool cells per pool, each token attends top_pools selected pools plus its tail; sel rows are nw words.
// Split-K (attn): n_split threadgroups per kv head share the keys; partials [T][NH][n_split][D + 2] at part_off.
typedef struct {
    uint32_t D, NH, NKV, n_rot, pos0, T, qf_off, k_off, v_off, q_off, gate_off, att_off, qn_off, kn_off; float eps, base;
    uint32_t use_sel, kpool, top_pools, nw, n_split, part_off, split_keys, split_max;
    // Muse Glimmer: q_sep, q rows [T][QD] at qf_off and the gate already at gate_off (no interleave); rope_norm, GPT-J
    // pairs (2i, 2i+1) at the plain position (no mrope); n_swa > 0, a token at p sees keys k > p - n_swa
    uint32_t q_sep, rope_norm, n_swa;
    uint32_t n_key;   // fa_*, != 0: every token sees keys 0 .. n_key - 1, not only those up to its own (image encoder)
} ATT;

// QSA indexer: NH heads of D dims; pools j_lo .. are completed by this block; sc_stride floats of scores per token
typedef struct {
    uint32_t T, pos0, NH, D, n_rot, kpool, top_pools, nw, kr_off, q_off, qn_off, kn_off, sc_stride, j_lo; float eps, base;
} IDX;

// MoE: NE experts, top K, E embedding, FF expert width. n_ab: elements for swiglu (a = silu(a) * b).
// list_off/cnt_off/list_stride: per-expert entry lists in I.
typedef struct {
    uint32_t NE, K, E, FF, T, lg_off, ids_off, w_off, a_off, b_off, n_ab, eo_off, sh_off, sg_off, out_off,
             list_off, cnt_off, list_stride;
    uint32_t mg_pos, layer;   // token t's router record in buffer 3 at 2 * (mg_pos + t); mg_pos ~0u: none (MTP layer)
} MOE;
// a routing choice, xor-ed per position into a signature of the experts chosen at every layer (same in C)
static inline uint32_t route_hash(uint32_t layer, uint32_t e) {
    uint32_t h = (layer * 1024 + e + 1) * 0x9E3779B1u; h ^= h >> 15; h *= 0x2C1B3C6Du; return h ^ (h >> 12);
}

// per-layer embeddings: K conv width, dil dilation, hist history rows; w*_off norm and conv weights in S
typedef struct {
    uint32_t E, H, K, dil, hist, T, key_off, val_off, res_off, gated_off, nrm_off, wk_off, wq_off, wc_off, wconv_off; float eps;
    uint32_t ckpt;   // as in LIN: the history after each token t < ckpt, slot t of buffer 4
} PLE;

// MTP input: embed_q8_0 rows e[t] = token_embd[I[tok_off + t]] (row_bytes per row at w_off of its chunk);
// mtp_concat rows cat[t][s] = [en[t], hn[t][s]] for eh_proj
typedef struct { uint64_t w_off; uint32_t E, H, T, row_bytes, tok_off, e_off, en_off, hn_off, cat_off; } MTPP;
// argmax_row: I[out_off] = first index of the largest of A[x_off .. x_off + n); inv_temp > 0: of
// A * inv_temp + gumbel_noise(s0, s1, pos, i), a sample of softmax(A / temp) (Gumbel-max), among the tokens with
// A * inv_temp >= max(A) * inv_temp + cut (min-p: cut = log(min_p), -inf keeps every token), and, as metalmoe_sample,
// among the top_k largest (0: all) and the top_p mass of those (1: all; top-p looks at the TOPP_MAX largest at most)
typedef struct { uint32_t x_off, n, out_off; float inv_temp, cut; uint32_t s0, s1, pos, top_k; float top_p; } AMX;
#define TOPP_MAX 1024
// a float's bits as an unsigned key in the same order (no NaN): the k-th largest by radix select is exact
static inline uint32_t fkey(uint32_t u) { return u & 0x80000000u ? ~u : u | 0x80000000u; }
static inline uint32_t fkey_inv(uint32_t k) { return k & 0x80000000u ? k & 0x7FFFFFFFu : ~k; }
static inline uint32_t mix32(uint32_t h) { h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; return h ^ (h >> 16); }
// Gumbel noise of token i at position pos: the same on CPU and GPU, so a sample depends only on (seed, pos, logits)
static inline float gumbel_noise(uint32_t s0, uint32_t s1, uint32_t pos, uint32_t i) {
    float u = ((mix32(s0 ^ mix32(s1 ^ mix32(pos ^ mix32(i)))) >> 8) + 0.5f) * (1.0f / 16777216.0f);   // (0, 1)
#ifdef __METAL_VERSION__
    return -precise::log(-precise::log(u));
#else
    return -logf(-logf(u));
#endif
}
static inline float exp_p(float x) {
#ifdef __METAL_VERSION__
    return precise::exp(x);
#else
    return expf(x);
#endif
}

// Inkling 2 (src/kernels/inkling2.metal, host src/inkling2_metal.m). *_off: floats into A, or into S for weights.
#define INK_MAXB 12   // stored residual-stream starts (attention over depth) per token
// mix: query j (< nq weight rows; outputs j >= nq reuse row nq - 1) of q [nq][E] at S + q_off mixes the nb stored
// normalized states blk[] and norm(cur); out row t of query j at out_off + j * out_js + t * E
typedef struct { uint32_t T, E, nb, nq, cur_off, q_off, out_off, out_js; uint32_t blk[INK_MAXB]; } IMIX;
// y[t] = x[t] / rms(x[t]) * g (g_off ~0u: no gamma)
typedef struct { uint32_t n, x_off, xs, y_off, ys, g_off; float eps; } IRMS;
// x = x - tanh(fg) x + tanh(gain) msg, T rows of E
typedef struct { uint32_t T, E, x_off, m_off, gain_off, fg_off; } ICTL;
// causal conv over T tokens, C channels, width K, dyn taps per head (dyn_off ~0u: none); history at st_off in buffer 2.
// log_off != ~0u (speculative verify): rows [K-1 + T][C] at log_off in buffer 4, the history then the raw inputs
typedef struct { uint32_t T, C, K, heads, x_off, dyn_off, w_off, st_off, log_off; } ICONV;
#define IDS_KEYS 256   // decode attention (ink_attn_dec): keys per split at least
#define IDS_MAX 64     // and at most this many splits
// attention: cells: K/V cache rows per slot (a ring when n_swa != 0); ext: rows of the relative-bias table
typedef struct {
    uint32_t T, pos0, H, KV, D, R, ext, n_swa, cells, q_off, k_off, v_off, r_off, sink_off, gt_off, att_off, qc_off, rc_off, rb_off;
    uint32_t log_tau; float qk_clip, rel_t, alpha, log_floor, eps;
    uint32_t part_off, nsplit, chunk;   // decode split over the keys (ink_attn_dec): partials, splits, keys per split
} IATT;
// residual: push: blk[t] = norm(cur[t]), cur = a; else cur += a (T rows of E)
typedef struct { uint32_t T, E, cur_off, a_off, blk_off, push; } IRES;
typedef struct { uint32_t E, cur_off, o_off, x_off, post_off, next_off; float post_eps, next_eps; } GPOST;   // glim_post
// MoE: sigmoid router with selection bias, SITU, weighted sum with per-expert scales (S offsets, ~0u: none)
typedef struct {
    uint32_t T, NE, K, E, FF, lg_off, ids_off, w_off, b_off, gus_off, ds_off, gu_off, h_off, eo_off, y_off;
    float w_scale, beta, lbeta;
} IMOE;

// Mistral 5 (src/kernels/mistral5.metal, host src/mistral5.m). *_off: floats into A, or into S for weights.
// three residual streams [T][3][E] at st_off. write: st = mix st + w (u + u2) (u2_off ~0u: none); then n_rd reads:
// out[k] = rms(sum_s rd[k][s] st[s]) * g[k]
typedef struct {
    uint32_t T, E, st_off, u_off, u2_off, write, n_rd, g_off[2], out_off[2];
    float mix[9], w[3], rd[6], eps;
} M5RES;
// y[t] = (x - mean) / sqrt(var + eps) * w + b, T rows of n
typedef struct { uint32_t n, x_off, y_off, w_off, b_off; float eps; } M5LN;
// q [T][QD] as half into the fa layout (one kv head), k and v [T][D] into the caches at pos0
typedef struct { uint32_t T, D, QD, pos0, q_off, k_off, v_off; } M5KV;
// indexer: tokens t0 .. t0 + nt score the n cells, sum_h w_h relu(q_h . key) * scale, and each keeps the best top of those
// it sees (bits, nw words)
typedef struct { uint32_t t0, nt, n, pos0, NH, D, top, nw, q_off, w_off, sc_stride; float scale; } M5SEL;
// router: sigmoid, top K of probability (or logit) + bias; sum: y = rms(sum_k w_k eo_k) * g over the latent L
typedef struct { uint32_t NE, K, L, lg_off, ids_off, w_off, b_off, bias_logit, eo_off, y_off, g_off; float scale, eps; } M5MOE;
typedef struct { uint32_t n, off; float clamp; } M5ACT;   // x = relu(clamp tanh(x / clamp))^2
// Gated DeltaProduct: H heads, key dim D = 128, value dim V = 64, M5_R delta updates (steps) per token: decay before the
// first, read after the last. in_off: conv output rows of C = H (D + R (D + V)). Per head: q [H][T][D], k [H][R T][D],
// v [H][R T][V], be [H][R T], g [H][T] (log decay; the prefill replaces it with its running sum per chunk).
// w_s, u_s, aq_s: chunked prefill scratch [H][R T][D], [H][R T][V], [H][T][M5_GC]
#define M5_R 3
#define M5_CT 21   // tokens per chunk: 63 steps
#define M5_GC 64
typedef struct {
    uint32_t T, C, H, D, V, in_off, q_off, k_off, v_off, be_off, g_off, al_off, bl_off, gate_off, o_off, dtb_off, a_off, nw_off, w_s, u_s, aq_s;
    uint32_t ckpt;   // m5_gdp_rule: as in LIN, the state after each token t < ckpt, slot t of buffer 4
    float eps, decay_min;
} M5GDP;

// Image encoders (src/kernels/vit.metal, host src/vit.m): T rows, patches or cells, from r0 on. *_off: floats into A, ints into I;
// b*, w_off: vectors in S.
// vit_qkv: q, k, v [T][H * D] and their biases into the fa layout, q and k turned by the row's two coordinates I[at_off + 2 row]:
// the first turns the first half of a head by base^(-4c / D), the second the rest by base^(-(4c + shift) / D). split: the
// pairs are values c and c + D / 2 of a head, not 2c and 2c + 1
// vit_fold: the patches I[cell_off + 4 row + s] of cell row of x [E] into row t of y, one after the other (cat) or [4c + s]
typedef struct { uint32_t T, r0, H, D, E, q_off, k_off, v_off, bq, bk, bv, at_off, x_off, y_off, cell_off, cat, split; float base, shift; } VIT;
// rows of n. vit_gelu: x = gelu(x + b), the exact one or its tanh form; vit_add: x += w a + b
typedef struct { uint32_t T, n, x_off, a_off, w_off, b_off, exact; } VACT;

// DSpark drafter of Inkling 2 (src/kernels/dspark.metal). Buffers: T the target's activations, A the drafter's, S its
// small f32 weights, KV its context K/V cache in half.
#define DS_NL 3
// context of positions pos0 .. pos0 + T - 1: out l < 3 = norm(sum_k mix[l][k] tap_k) * S[g_off[l]] at out_off[l] + t*E;
// l = 3: the Markov state input, frnn ring row (pos0 + t) % fr_cells
typedef struct { uint32_t T, E, pos0, tap_off[4], out_off[DS_NL], fr_off, fr_cells, g_off[4]; float mix[16]; } DSMIX;
// threadgroup (kv head, t, layer): k = norm(k) * S[kn_off], NeoX RoPE at pos0 + t, k and v as half into cell pos % cells
typedef struct { uint32_t T, D, KV, pos0, k_off[DS_NL], v_off[DS_NL], kn_off[DS_NL], kc_off[DS_NL], vc_off[DS_NL], cells[DS_NL]; } DSKV;
// threadgroup (head, row) of the block: per-head norm (q heads h < H, then kv heads) and NeoX RoPE at pos0 + row
typedef struct { uint32_t H, KV, D, pos0, q_off, k_off, qn_off, kn_off; } DSQK;
// block attention: threadgroup (kv head, split), one simdgroup; the G * R queries of the group over the nc context keys
// (cells lo .. lo + nc - 1, ring of cells) and the R block keys; partials [kv head][split][G * R][D + 2]
typedef struct { uint32_t H, KV, D, R, nc, lo, cells, kc_off, vc_off, q_off, k_off, v_off, part_off, nsplit, chunk, att_off; } DSATT;
#ifndef __METAL_VERSION__
// Splits of the decode attention (kernel attn): each threadgroup of QT tokens derives its split length from its own
// keys (window start of its first token to its last token), so take the most splits any group needs to cover them.
static inline uint32_t att_splits(uint32_t pos0, uint32_t T, uint32_t QT, uint32_t n_swa, uint32_t split_keys, uint32_t split_max) {
    uint32_t ns = 1;
    for (uint32_t t0 = 0; t0 < T; t0 += QT) {
        uint32_t n0 = pos0 + t0 + 1, n_max = pos0 + (t0 + QT < T ? t0 + QT : T), w0 = n_swa && n0 > n_swa ? n0 - n_swa : 0;
        uint32_t nk = n_max - w0, per = (nk + split_max - 1) / split_max;
        uint32_t len = ((per > split_keys ? per : split_keys) + 7) / 8 * 8, s = (nk + len - 1) / len;   // 8: KCH
        if (s > ns) ns = s;
    }
    return ns;
}
#endif
// Markov head step r (1-based): ids[r - 1] is the previous token; w1 bf16 rows in buffer 3 from w1_off (elements)
typedef struct { uint32_t E, R, r, st_off, joint_off, hx_off, fr_off, c_off, b_off, mk_off, z_off, hb_off, hob_off; uint64_t w1_off; } DSMK;

#endif
