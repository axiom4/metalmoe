// Metal state of the engine, shared by metal_setup.m (pipelines, weights, buffers) and metalmoe_metal.m (encoding a block).
// Built without ARC: every Metal object lives as long as the engine.
#import <Metal/Metal.h>
#include "metalmoe_internal.h"
#include "gpu_params.h"

#define T_MAX 2048        // tokens per prefill block (512 and 1024 measured slower)
#define ATT_SPLIT_CAP 128 // decode attention split-K: capacity of the partials buffer, in splits per kv head
extern int att_split_keys, att_split_max;   // about this many keys per split, at most this many splits (<= ATT_SPLIT_CAP)

// Kernels with a single pipeline. The matmul kernels come in one pipeline per weight type (arrays in gpu).
#define PIPELINES(X) \
    X(pack_half) X(hc_norm) X(hc_lo) X(hc_out) X(hc_combine) X(ablate) \
    X(ssm_conv) X(l2_heads) X(delta_rule) X(gdn_prep) X(gdn_chunk) X(gdn_norm) \
    X(attn_prep) X(attn) X(attn_merge) X(fa) X(fa_sparse) X(idx_prep) X(idx_pool) X(idx_select) \
    X(router_topk) X(moe_lists) X(moe_offs) X(swiglu) X(moe_sum) X(ple_gate) X(ple_conv) \
    X(embed_q8_0) X(mtp_concat) X(argmax_row) X(attn_prep_q8) X(attn_q8) X(fa_q8) X(fa_sparse_q8) X(fa_d128) X(mv1_q4_K) X(mvg1_q4_K) X(mq32_q4_K) X(mq64_q4_K) X(mq128_q4_K) X(attn1) X(glim_post) \
    X(ink_rms) X(ink_mix) X(ink_ctrl) X(ink_conv) X(ink_qk) X(ink_attn) X(ink_attn_dec) X(ink_attn_comb) X(ink_fa) X(ink_resid) X(ink_copy) X(ink_router) X(ink_situ) X(ink_moe_sum) \
    X(ds_mix) X(ds_kv) X(ds_qk) X(ds_attn) X(ds_comb) X(ds_silu) X(ds_joint) X(ds_gru) X(ds_z)

enum { WT_Q8_0, WT_Q4_K, WT_BF16, WT_F32, WT_Q3_K, WT_Q5_K, WT_Q6_K, WT_Q2_K, WT_NVFP4, WT_N };   // weight types with GPU matmuls: index into the pipeline arrays

typedef id<MTLComputePipelineState> kpipe;
typedef struct { id<MTLBuffer> buf; const uint8_t *base; size_t len; } wchunk;   // no-copy window of the GGUF mmap
// offsets (floats) of one layer's small f32 weights in S
typedef struct { uint32_t hc_attn_norm, hc_ffn_norm, conv, dtb, a, ssm_norm, qn, kn, iqn, ikn, ple_wk, ple_wq, ple_wc, ple_conv, abl; } soffs;

typedef struct {
    id<MTLDevice> dev; id<MTLCommandQueue> cq;
#define X(name) kpipe name;
    PIPELINES(X)
#undef X
    kpipe mv[WT_N], mv8[WT_N], mm[WT_N], mh64[WT_N], mh128[WT_N];   // matvec (up to 4, 8 tokens); simdgroup matmul; tensor matmul, 64 / 128 columns
    kpipe mvg[WT_N];          // gate + up matvec with SwiGLU (up to 4 tokens)
    int tensor_mm;            // 1: matmul2d on the tensor units, 0: simdgroup_float8x8 (METALMOE_MM=simd)
    int kv_q8; size_t kv_rb;  // K/V cache rows: q8_0 (METALMOE_KV=q8) or half; bytes per position

    // weights
    wchunk ch[64]; int nch;   // the big ones, read in place from the mmap
    id<MTLBuffer> S;          // small f32 ones (norms, conv kernels, dt, A), copied; so[] and s_out_norm index it
    soffs so[MAX_LAYERS]; uint32_t s_out_norm, s_enorm, s_hnorm, s_head_norm;   // the last three: MTP

    // per-block scratch, sized for T_MAX tokens
    id<MTLBuffer> act;        // f32 activations; the offsets below (floats) locate each tensor
    uint32_t res, xn, lo, inj, gate, cur, blk,         // hyper-connections: residual streams in res, block output in blk
             qkvz, ba, conv, o, gw, gu, gaq, gg,       // DeltaNet (gw..gg: chunked-path scratch)
             qf, kraw, vraw, q, qh, gt, att, attp,     // attention (qh: half q for fa; attp: split-K partials)
             kri, qi,                                  // indexer
             lg, w, ea, eb, eo, sa, sb, sh, sg,        // MoE: router, routed experts, shared expert
             lg2, w2,                                  // expert cache prefetch: next layer's router on this input
             emb, pkey, pval, pgated, pnrm, logits,    // PLE, head
             mres, mtp_logits;                         // MTP: its residual streams (target rows stay in res), head
    id<MTLBuffer> rmg;        // per position: min over layers of the router's p_K - p_{K+1} (float bits), route signature
    id<MTLBuffer> ecnt;       // [layer][expert]: tokens routed there since metalmoe_gpu_init (MTP layer excluded)
    id<MTLBuffer> I;          // ints: router ids, per-expert entry lists and counts, list offsets, packed-row sources
    uint32_t i_ids, i_list, i_cnt, i_offs, i_prow, i_tok;   // i_tok: token ids embedded on the GPU (MTP)
    id<MTLBuffer> xh;         // half activations packed for mh
    id<MTLBuffer> stg[2];     // CPU-built block inputs (residual rows, PLE rows); double-buffered so the CPU fills block i+1
                              // while the GPU runs block i

    // state carried across blocks
    id<MTLBuffer> conv_state[MAX_LAYERS], ssm_state[MAX_LAYERS];   // DeltaNet
    id<MTLBuffer> kc[MAX_LAYERS], vc[MAX_LAYERS];                  // attention K/V cache [n_ctx] rows of kv_rb bytes (NKV * D values)
    id<MTLBuffer> ikr[MAX_LAYERS], ikp[MAX_LAYERS];                // QSA indexer: raw keys [n_ctx][D], pooled keys [n_ctx/kpool][D]
    id<MTLBuffer> sel, sc;    // QSA, per block token: selected-pool bits [T_MAX][nw], pool scores [T_MAX][32 nw]
    uint32_t nw;
    id<MTLBuffer> mpos;       // per cell: M-RoPE position (t, h, w, 0), written by gather_block
    id<MTLBuffer> hist;       // PLE conv history
    id<MTLBuffer> ck_conv[MAX_LAYERS], ck_ssm[MAX_LAYERS], ck_hist;   // MTP verify: recurrent states after its first token
    int last_T;               // tokens in the last block (its residual rows feed the MTP layer)
    float temp, min_p, top_p; int top_k; uint64_t seed;   // speculative decoding: temperature (0: greedy), min-p and seed, metalmoe_set_sampling
    int mtp_pending, draft;   // MTP: the entry of the last position still to run; else the draft for the next token
    struct ecache *ec;        // expert cache (expert_cache.m), NULL when off
    gguf shf; W sw[MAX_LAYERS][3];   // shadow experts (METALMOE_SHADOW, with the cache): low-bit gate, up, down of each
    int shadow;                      // main layer, read where the cache has no slot yet; 1 when loaded
    id<MTLBuffer> pool;       // its slots: [slot][gate, up, down]
    uint32_t i_tbl, i_pred;   // its table in I: [layer][expert] -> slot; the next layer's guessed picks [T][K]
} gpu;

// shared with the Inkling 2 host (inkling2_metal.m)
int load_pipelines(gpu *g);                                  // compile the kernels, every pipeline
void map_tensors(gpu *g, gguf *f, const gtensor **ts, int n);   // no-copy chunks over the tensors' mmap ranges
int wtype(int t);                                            // GGUF type -> WT_* (exits when there is no GPU matmul)
wchunk *chunk_of(gpu *g, const W *w);                        // the chunk holding w
uint32_t mv_lanes(uint32_t n_in);                            // threads per matvec row

typedef struct ecache ecache;
#define SHADOW_LOAD_MAX 64   // picks per handshake up to which shadow mode runs misses on the shadow (decode)
size_t ecache_bytes(void);                         // METALMOE_EXPERT_CACHE_GB, 0: off
int ecache_is_expert(const metalmoe *m, const void *d);   // a routed-expert tensor of a main layer
void ecache_init(gpu *g, metalmoe *m);                // after the I buffer exists
id<MTLComputeCommandEncoder> ecache_handshake(gpu *g, id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> e, int il, int n, int pf);
void ecache_release(gpu *g);
