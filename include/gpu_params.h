// Kernel parameter structs, shared by the host and the Metal kernels so their layouts cannot drift.
// The Makefile pastes this file into the Metal source after src/kernels/common.metal.
// Units: *_off fields are offsets in floats into the activation buffer A (in ints for buffer I, in floats for the
// small-weight buffer S); strides count floats. Activations are token-major: row t of a [T][n] tensor is at off + t*n.
#ifndef GPU_PARAMS_H
#define GPU_PARAMS_H
#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

#define MV_MAX_T 4   // up to this many tokens the matvec kernel beats the tiled matmul

// matvec (T <= MV_MAX_T): y[slot][row] = W_e[row] . x[slot]; W_e = W + ids[slot]*e_stride when e_stride != 0 (MoE decode)
// lanes: threads per row, a power of two <= 32 (256 / lanes rows per threadgroup).
// lo_lr != 0: the hyper-connection down projection, hc_lo fused: y / lo_h, then silu on rows < lo_lr, rows >= lo_lr to inj
// n_tok: dense weights (e_stride 0), tokens sharing each weight load; slot s (grid y, MoE) reads x row s / x_div.
typedef struct {
    uint32_t n_in, n_out; uint64_t w_off, e_stride; uint32_t x_off, x_stride, y_off, y_stride, lanes;
    uint32_t lo_lr, lo_h, inj_off, n_tok, x_div;
} MV;

// tiled matmul. Columns are tokens, or (use_list, MoE) the entries of expert e's list: entry v -> x row v / x_div, y row v.
// offs_off (mh, list mode): first packed activation row of each expert.
typedef struct {
    uint32_t n_in, n_out; uint64_t w_off, e_stride, row_bytes;
    uint32_t x_off, x_stride, y_off, y_stride, T, use_list, list_off, cnt_off, list_stride, x_div, offs_off;
} MM;

// pack_half: X[r] = half(A[x_off + src(r) * x_stride]), src(r) = r (dense) or I[prow_off + r] / x_div (MoE packed rows)
typedef struct { uint32_t n_in, rows, x_off, x_stride, use_list, prow_off, x_div; } PK;

// hyper-connections: E embedding, H streams, LR low-rank width, n_lo rows of the down projection
// g_off: stream norm weights; comb: hc_norm first applies the previous block's hc_combine
typedef struct { uint32_t E, H, LR, n_lo, T, xn_off, lo_off, gate_off, inj_off, out_off, res_off, blk_off, g_off, comb; float eps; } HC;

// Gated DeltaNet. C conv channels, K conv width, QZ qkvz row width, Dk head dim, HK key heads, HV value heads.
// w_s, u_s, aq_s, g_s: chunked-path scratch W, U [HV][T][Dk], Aqk [HV][T][64], log-decay prefix [HV][T].
typedef struct {
    uint32_t C, K, QZ, T, x_off, out_off, w_off, Dk, HK, HV, ba_off, z_off, o_off, dtb_off, a_off, nw_off; float eps;
    uint32_t w_s, u_s, aq_s, g_s;
    uint32_t ckpt;   // > 0: also save the recurrent state after token ckpt - 1 (buffer 4), for a rollback (MTP verify)
} LIN;

// full attention. D head dim, NH q heads, NKV kv heads; rope on the first n_rot dims.
// QSA (use_sel): kpool cells per pool, each token attends top_pools selected pools plus its tail; sel rows are nw words.
// Split-K (attn): n_split threadgroups per kv head share the keys; partials [T][NH][n_split][D + 2] at part_off.
typedef struct {
    uint32_t D, NH, NKV, n_rot, pos0, T, qf_off, k_off, v_off, q_off, gate_off, att_off, qn_off, kn_off; float eps, base;
    uint32_t use_sel, kpool, top_pools, nw, n_split, part_off, split_keys, split_max;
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
} MOE;

// per-layer embeddings: K conv width, dil dilation, hist history rows; w*_off norm and conv weights in S
typedef struct {
    uint32_t E, H, K, dil, hist, T, key_off, val_off, res_off, gated_off, nrm_off, wk_off, wq_off, wc_off, wconv_off; float eps;
    uint32_t ckpt;   // as in LIN: the history after token ckpt - 1 into buffer 4
} PLE;

// MTP input: embed_q8_0 rows e[t] = token_embd[I[tok_off + t]] (row_bytes per row at w_off of its chunk);
// mtp_concat rows cat[t][s] = [en[t], hn[t][s]] for eh_proj
typedef struct { uint64_t w_off; uint32_t E, H, T, row_bytes, tok_off, e_off, en_off, hn_off, cat_off; } MTPP;
// argmax_row: I[out_off] = first index of the largest of A[x_off .. x_off + n)
typedef struct { uint32_t x_off, n, out_off; } AMX;

#endif
