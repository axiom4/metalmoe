// Metal forward pass for Qwen4-35B-A3B. Host side only: the math lives in src/kernels/*.metal.
// metalmoe_eval_gpu evaluates tokens in blocks of up to T_MAX (prefill) or one at a time (decode, T = 1).
// One block = one command buffer: per layer PLE, hyper-connection mix, DeltaNet or attention, MoE.
#include "metal_gpu.h"
#include "quant.h"
#include <stdio.h>
#include <dispatch/dispatch.h>
#include <stdlib.h>
#include <string.h>

int att_split_keys = 32, att_split_max = 64;   // tests/split_bench.c: 32-128 keys within ~5% at 1.4k-31k, no split ~2x slower

// ---------------------------------------------------------------- encoding helpers
// One block being encoded. stage() may swap cb and e (profiling), so encoders always go through the pass.
typedef struct {
    metalmoe *m; gpu *g;
    id<MTLCommandBuffer> cb; id<MTLComputeCommandEncoder> e;
    int T, pos0;   // tokens in the block, position of the first
    int indep;     // set by concurrent(): the next dispatch skips its barrier
    int fuse_lo;   // set by hc_mix: the next matvec is the hc down projection with hc_lo fused
    int ckpt;      // recurrent kernels also save their state after each token t < ckpt, slot t (verify rollback)
} pass;

// The encoder is concurrent: every dispatch waits for all earlier ones (a barrier) unless concurrent() precedes it.
// Only for single-dispatch matvecs (T <= MV_MAX_T): larger T packs X into the shared g->xh first.
static void concurrent(pass *b) { b->indep = b->T <= MV_MAX_T; }
static id<MTLComputeCommandEncoder> new_encoder(id<MTLCommandBuffer> cb) {
    return [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
}

static void bind(pass *b, int i, id<MTLBuffer> buf) { [b->e setBuffer:buf offset:0 atIndex:i]; }
static void bind_at(pass *b, int i, id<MTLBuffer> buf, size_t byte_off) { [b->e setBuffer:buf offset:byte_off atIndex:i]; }
#define ARGS(b, i, p) [(b)->e setBytes:&(p) length:sizeof(p) atIndex:(i)]
static void run3(pass *b, kpipe p, NSUInteger gx, NSUInteger gy, NSUInteger gz, NSUInteger threads) {
    if (!b->indep) [b->e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    b->indep = 0;
    [b->e setComputePipelineState:p];
    [b->e dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}
static void run(pass *b, kpipe p, NSUInteger groups, NSUInteger threads) { run3(b, p, groups, 1, 1, threads); }
static void grid(pass *b, kpipe p, NSUInteger n) { run(b, p, (n + 255) / 256, 256); }   // one thread per element

// ---------------------------------------------------------------- profiling (METALMOE_PROF=1)
// Splits the command buffer at each stage boundary and sums GPU time per label; off by default (one buffer per block).
#define NPROF 16
static const char *prof_name[NPROF]; static double prof_t[NPROF], gpu_busy; static int prof_on = -1, n_blocks;
static void stage(pass *b, int id, const char *name) {
    if (prof_on < 0) prof_on = getenv("METALMOE_PROF") != NULL;
    if (!prof_on) return;
    [b->e endEncoding]; [b->cb commit]; [b->cb waitUntilCompleted];
    prof_name[id] = name; prof_t[id] += b->cb.GPUEndTime - b->cb.GPUStartTime;
    b->cb = [b->g->cq commandBuffer]; b->e = new_encoder(b->cb);
}
void metalmoe_gpu_prof_dump(void) {
    double tot = 0; for (int i = 0; i < NPROF; i++) tot += prof_t[i];
    for (int i = 0; i < NPROF; i++) if (prof_name[i]) fprintf(stderr, "  %-14s %8.1f ms %5.1f%%\n", prof_name[i], prof_t[i] * 1e3, 100 * prof_t[i] / tot);
    if (n_blocks) fprintf(stderr, "  GPU busy %.2f ms per block over %d blocks\n", gpu_busy * 1e3 / n_blocks, n_blocks);
    memset(prof_t, 0, sizeof prof_t); gpu_busy = 0; n_blocks = 0;
}

// ---------------------------------------------------------------- matmuls
int wtype(int t) {
    switch (t) {
    case T_Q8_0: return WT_Q8_0;
    case T_Q4_K: return WT_Q4_K;
    case T_BF16: return WT_BF16;
    case T_F32: return WT_F32;
    case T_Q3_K: return WT_Q3_K;
    case T_Q5_K: return WT_Q5_K;
    case T_Q6_K: return WT_Q6_K;
    case T_Q2_K: return WT_Q2_K;
    case T_NVFP4: return WT_NVFP4;
    case T_MXFP4: return WT_MXFP4;
    }
    fprintf(stderr, "no GPU matmul for type %d\n", t); exit(1);
}

wchunk *chunk_of(gpu *g, const W *w) {
    // the whole tensor: neighbouring chunks share a page, and one starting in it belongs to the next chunk
    const uint8_t *p = w->d; size_t n = row_bytes(w->type, w->ne0) * w->ne1 * w->ne2;
    for (int i = 0; i < g->nch; i++) if (p >= g->ch[i].base && p + n <= g->ch[i].base + g->ch[i].len) return &g->ch[i];
    fprintf(stderr, "weight not in a GPU chunk\n"); exit(1);
}

// threads per matvec row, as mv_lanes in matmul.metal: 32, or fewer for short rows (n_in < 1024)
uint32_t mv_lanes(uint32_t n_in) {
    uint32_t n = n_in / 32, L = 32;
    while (L > n && L > 1) L >>= 1;
    return L;
}

// rows of X as half into g->xh, for mh: dense (T rows from x) or list (MoE entries in packed order)
static void pack(pass *b, uint32_t n_in, uint32_t rows, uint32_t x, uint32_t xs, int list, uint32_t x_div) {
    gpu *g = b->g;
    PK p = { .n_in = n_in, .rows = rows, .x_off = x, .x_stride = xs, .use_list = list, .prow_off = g->i_prow, .x_div = x_div };
    bind(b, 0, g->act); bind(b, 1, g->I); ARGS(b, 2, p); bind(b, 3, g->xh);
    grid(b, g->pack_half, (NSUInteger)rows * n_in / 4);
}

// Y[T][n_out] = X[T][n_in] W^T. x/y: offsets in act; strides in floats (0: n_in / n_out); n_out 0: every row of W.
// matvec for small T, else the tensor matmul (after packing X as half) or the simdgroup one.
static void matmul(pass *b, const W *w, uint32_t x, uint32_t y, int T, uint32_t xs, uint32_t ys, int64_t n_out) {
    gpu *g = b->g;
    wchunk *c = chunk_of(g, w);
    int wt = wtype(w->type);
    uint32_t n_in = (uint32_t)w->ne0, no = (uint32_t)(n_out ? n_out : w->ne1);
    uint64_t off = (uint64_t)((const uint8_t *)w->d - c->base);
    if (!xs) xs = n_in;
    if (!ys) ys = no;
    bool tensor = T > MV_MAX_T && g->tensor_mm;
    if (tensor) pack(b, n_in, T, x, xs, 0, 1);
    bind(b, 0, c->buf); bind(b, 1, g->act); bind(b, 2, g->I);
    if (T <= MV_MAX_T) {
        MV p = { .n_in = n_in, .n_out = no, .w_off = off, .x_off = x, .x_stride = xs, .y_off = y, .y_stride = ys,
                 .lanes = mv_lanes(n_in), .n_tok = T, .x_div = 1 };
        if (b->fuse_lo) { p.lo_lr = b->m->hc_lr; p.lo_h = b->m->hc; p.inj_off = g->inj; b->fuse_lo = 0; }
        ARGS(b, 3, p);
        run3(b, T <= 4 ? g->mv[wt] : g->mv8[wt], (no + 256 / p.lanes - 1) / (256 / p.lanes), 1, 1, 256);
        return;
    }
    MM p = { .n_in = n_in, .n_out = no, .w_off = off, .row_bytes = row_bytes(w->type, n_in), .x_off = x, .x_stride = xs,
             .y_off = y, .y_stride = ys, .T = T, .x_div = 1 };
    ARGS(b, 3, p);
    if (tensor) { bind(b, 4, g->xh); run3(b, g->mh128[wt], (no + 63) / 64, (T + 127) / 128, 1, 128); }
    else run3(b, g->mm[wt], (no + 63) / 64, (T + 31) / 32, 1, 128);
}

// matmul with f32 activations, for outputs that pick discrete choices (router, indexer) where half inputs flip near-ties
static void matmul_f32(pass *b, const W *w, uint32_t x, uint32_t y, int T, uint32_t xs, uint32_t ys, int64_t n_out) {
    int t = b->g->tensor_mm; b->g->tensor_mm = 0;
    matmul(b, w, x, y, T, xs, ys, n_out);
    b->g->tensor_mm = t;
}

// MoE expert matmul over the T*K routed entries; entry v = token * K + slot reads x row v / x_div, writes y row v.
// T <= MV_MAX_T: matvec on the T*K selected experts. Larger T: per expert over its entry list (moe_lists, moe_offs for mh).
// mat >= 0: the expert cache holds this layer's experts, mat = 0 gate, 1 up, 2 down; tbl: the layer's slot table in I.
// sw: the shadow copy of this matrix: the experts with a slot run from the pool, the others from sw (two dispatches).
static void exp_run(pass *b, id<MTLBuffer> buf, int wt, uint64_t off, uint64_t es, uint64_t rb, uint32_t n_in, uint32_t x,
                    uint32_t y, uint32_t xs, uint32_t x_div, uint32_t n_out, uint32_t tbl, uint32_t shadow) {
    gpu *g = b->g; metalmoe *m = b->m; int T = b->T, K = m->n_expert_used;
    bind(b, 0, buf); bind(b, 1, g->act); bind(b, 2, g->I);
    if (T <= MV_MAX_T) {   // one slot per entry: x_div == K, the K slots of a token read its row; x_div == 1, own row
        MV p = { .n_in = n_in, .n_out = n_out, .w_off = off, .e_stride = es, .x_off = x, .x_stride = xs,
                 .y_off = y, .y_stride = n_out, .lanes = mv_lanes(n_in), .n_tok = 1, .x_div = x_div, .tbl_off = tbl, .shadow = shadow };
        ARGS(b, 3, p);
        run3(b, g->mv[wt], (n_out + 256 / p.lanes - 1) / (256 / p.lanes), (NSUInteger)T * K, 1, 256);
        return;
    }
    MM p = { .n_in = n_in, .n_out = n_out, .w_off = off, .e_stride = es, .row_bytes = rb, .x_off = x, .x_stride = xs,
             .y_off = y, .y_stride = n_out, .T = T, .use_list = 1, .list_off = g->i_list, .cnt_off = g->i_cnt,
             .list_stride = T_MAX, .x_div = x_div, .offs_off = g->i_offs, .tbl_off = tbl, .shadow = shadow };
    ARGS(b, 3, p);
    if (g->tensor_mm) { bind(b, 4, g->xh); run3(b, g->mh64[wt], (n_out + 63) / 64, (T + 63) / 64, m->n_expert, 128); }
    else run3(b, g->mm[wt], (n_out + 63) / 64, (T + 31) / 32, m->n_expert, 128);
}
static void matmul_exp(pass *b, const W *w, uint32_t x, uint32_t y, uint32_t xs, uint32_t x_div, uint32_t n_out, int mat,
                       uint32_t tbl, const W *sw) {
    gpu *g = b->g; int T = b->T, K = b->m->n_expert_used;
    uint32_t n_in = (uint32_t)w->ne0;
    uint64_t rb = row_bytes(w->type, n_in), es = rb * w->ne1, off;
    id<MTLBuffer> buf;
    if (mat >= 0) { buf = g->pool; off = mat * es; es *= 3; }
    else { wchunk *c = chunk_of(g, w); buf = c->buf; off = (uint64_t)((const uint8_t *)w->d - c->base); tbl = 0; }
    if (T > MV_MAX_T && g->tensor_mm) pack(b, n_in, (uint32_t)T * K, x, xs, 1, x_div);
    exp_run(b, buf, wtype(w->type), off, es, rb, n_in, x, y, xs, x_div, n_out, tbl, sw ? 1 : 0);
    if (!sw) return;
    wchunk *c = chunk_of(g, sw);
    uint64_t srb = row_bytes(sw->type, n_in);
    concurrent(b);   // disjoint entries: each expert runs in exactly one of the two
    exp_run(b, c->buf, wtype(sw->type), (uint64_t)((const uint8_t *)sw->d - c->base), srb * sw->ne1, srb, n_in, x, y, xs,
            x_div, n_out, tbl, 2);
}

// Decode SwiGLU y = silu(gate x) * (up x) in one mvg dispatch (shared expert: ex 0, up to 4 tokens; routed experts:
// ex 1, x row slot / K). mat >= 0: from the expert cache pool, where up sits one matrix after gate. Returns 0 when it
// does not apply (shapes or buffers differ, prefill); the caller then runs the two matvecs and swiglu.
static int glu_run(pass *b, const W *gw, const W *uw, uint32_t x, uint32_t y, int ex, int mat, uint32_t tbl) {
    gpu *g = b->g; int T = b->T, K = b->m->n_expert_used;
    if (T > (ex ? MV_MAX_T : 4) || gw->type != uw->type || gw->ne0 != uw->ne0 || gw->ne1 != uw->ne1) return 0;
    uint32_t n_in = (uint32_t)gw->ne0, n_out = (uint32_t)gw->ne1;
    uint64_t es = ex ? row_bytes(gw->type, n_in) * n_out : 0;
    MV p = { .n_in = n_in, .n_out = n_out, .e_stride = es, .x_off = x, .x_stride = n_in, .y_off = y, .y_stride = n_out,
             .lanes = mv_lanes(n_in), .n_tok = ex ? 1 : T, .x_div = ex ? K : 1 };
    id<MTLBuffer> buf;
    if (mat >= 0) { buf = g->pool; p.e_stride = 3 * es; p.glu_off = (int64_t)es; p.tbl_off = tbl; }
    else {
        wchunk *c = chunk_of(g, gw);
        if (c != chunk_of(g, uw)) return 0;
        buf = c->buf; p.w_off = (uint64_t)((const uint8_t *)gw->d - c->base);
        p.glu_off = (const uint8_t *)uw->d - (const uint8_t *)gw->d;
    }
    bind(b, 0, buf); bind(b, 1, g->act); bind(b, 2, g->I); ARGS(b, 3, p);
    run3(b, g->mvg[wtype(gw->type)], (n_out + 256 / p.lanes - 1) / (256 / p.lanes), ex ? (NSUInteger)T * K : 1, 1, 256);
    return 1;
}

// ---------------------------------------------------------------- hyper-connections
static HC hc_params(pass *b) {
    gpu *g = b->g; metalmoe *m = b->m;
    return (HC){ .E = m->n_embd, .H = m->hc, .LR = m->hc_lr, .T = b->T, .xn_off = g->xn, .lo_off = g->lo, .gate_off = g->gate,
                 .inj_off = g->inj, .out_off = g->cur, .res_off = g->res, .blk_off = g->blk, .eps = m->eps };
}
// H residual streams in res -> block input cur: RMS norm per stream, low-rank down/up projections, gated mean.
// Also leaves the per-stream inject weights for hc_combine. comb: first apply the pending hc_combine of the previous
// block (folded into the norm). Decode folds hc_lo into the down matvec: two dependent dispatches fewer.
static void hc_mix(pass *b, uint32_t s_norm, const W *down, const W *up, int comb) {
    gpu *g = b->g; int T = b->T;
    HC h = hc_params(b); h.n_lo = (uint32_t)down->ne1; h.g_off = s_norm; h.comb = comb;
    bind(b, 0, g->act); bind(b, 1, g->S); ARGS(b, 2, h);
    run(b, g->hc_norm, T * h.H, 256);
    b->fuse_lo = T <= MV_MAX_T;
    matmul(b, down, g->xn, g->lo, T, 0, h.n_lo, 0);
    if (T > MV_MAX_T) { bind(b, 0, g->act); ARGS(b, 1, h); grid(b, g->hc_lo, T * h.n_lo); }
    matmul(b, up, g->lo, g->gate, T, h.n_lo, 0, 0);
    bind(b, 0, g->act); ARGS(b, 1, h);
    grid(b, g->hc_out, T * h.E);
}
// res[t][s] += blk[t] * 2 sigmoid(inject[t][s]); only where no hc_mix follows directly (before PLE)
static void hc_combine(pass *b) {
    HC h = hc_params(b);
    bind(b, 0, b->g->act); ARGS(b, 1, h);
    grid(b, b->g->hc_combine, b->T * h.E * h.H);
}

// METALMOE_ABLATE: blk[t] -= s B (Bᵀ blk[t]) after the layer's attention and MoE blocks
static void ablate(pass *b, int il) {
    gpu *g = b->g; metalmoe *m = b->m;
    if (!m->abl[il]) return;
    HC h = hc_params(b); h.abl_off = g->so[il].abl; h.abl_k = m->abl_k; h.abl_s = m->abl_s[il];
    bind(b, 0, g->act); bind(b, 1, g->S); ARGS(b, 2, h);
    run(b, g->ablate, b->T, 256);
}

// ---------------------------------------------------------------- layer parts
// per-layer embeddings: project the block's PLE rows, gate them against each residual stream, dilated conv into res
static void encode_ple(pass *b, int il) {
    gpu *g = b->g; metalmoe *m = b->m; const layer *l = &m->L[il]; const soffs *so = &g->so[il]; int T = b->T;
    matmul(b, &l->ple_key, g->emb, g->pkey, T, 0, 0, 0);
    matmul(b, &l->ple_value, g->emb, g->pval, T, 0, 0, 0);
    PLE p = { .E = m->n_embd, .H = m->hc, .K = m->ple_conv_k, .dil = m->ple_ngram, .hist = (m->ple_conv_k - 1) * m->ple_ngram,
              .T = T, .key_off = g->pkey, .val_off = g->pval, .res_off = g->res, .gated_off = g->pgated, .nrm_off = g->pnrm,
              .wk_off = so->ple_wk, .wq_off = so->ple_wq, .wc_off = so->ple_wc, .wconv_off = so->ple_conv, .eps = m->eps,
              .ckpt = b->ckpt };
    bind(b, 0, g->act); bind(b, 1, g->S); ARGS(b, 2, p);
    run(b, g->ple_gate, T * m->hc, 256);
    bind(b, 2, g->hist); ARGS(b, 3, p); bind(b, 4, g->ck_hist);
    grid(b, g->ple_conv, m->n_embd * m->hc);
}

// Gated DeltaNet: cur -> blk. Projections, causal conv, l2 norm of q/k, delta rule (chunked on the tensor units for
// prefill, token by token otherwise) with the gated RMS norm, output projection.
static void encode_deltanet(pass *b, int il) {
    gpu *g = b->g; metalmoe *m = b->m; const layer *l = &m->L[il]; const soffs *so = &g->so[il]; int T = b->T;
    uint32_t Dk = m->ssm_d_state, HK = m->ssm_n_group, HV = m->ssm_dt_rank, C = 2 * HK * Dk + HV * Dk;
    matmul(b, &l->qkvz, g->cur, g->qkvz, T, 0, 0, 0);
    concurrent(b);
    matmul(b, &l->beta_alpha, g->cur, g->ba, T, 0, 0, 0);
    stage(b, 2, "lin_proj");
    LIN p = { .C = C, .K = m->ssm_conv_k, .QZ = C + HV * Dk, .T = T, .x_off = g->qkvz, .out_off = g->conv, .w_off = so->conv,
              .Dk = Dk, .HK = HK, .HV = HV, .ba_off = g->ba, .z_off = g->qkvz + C, .o_off = g->o, .dtb_off = so->dtb,
              .a_off = so->a, .nw_off = so->ssm_norm, .eps = m->eps, .w_s = g->gw, .u_s = g->gu, .aq_s = g->gaq, .g_s = g->gg,
              .ckpt = b->ckpt };
    bind(b, 0, g->act); bind(b, 1, g->S); bind(b, 2, g->conv_state[il]); ARGS(b, 3, p); bind(b, 4, g->ck_conv[il]);
    grid(b, g->ssm_conv, C);
    bool chunked = g->tensor_mm && T > MV_MAX_T && Dk == 128;
    if (chunked) { ARGS(b, 1, p); run(b, g->l2_heads, T * 2 * HK, Dk); }   // delta_rule normalises q, k itself
    stage(b, 3, "conv_l2");
    bind(b, 0, g->act); bind(b, 1, g->S); bind(b, 2, g->ssm_state[il]); ARGS(b, 3, p); bind(b, 4, g->ck_ssm[il]);
    if (chunked) {   // 64-token chunks, 32 state columns per threadgroup
        run(b, g->gdn_prep, (NSUInteger)((T + 63) / 64) * HV, 128);
        run(b, g->gdn_chunk, HV * (Dk / 32), 128);
        run(b, g->gdn_norm, (NSUInteger)T * HV, Dk);
    } else
        run(b, g->delta_rule, HV, 4 * Dk);
    stage(b, 4, "delta_rule");
    matmul(b, &l->ssm_out, g->o, g->blk, T, 0, 0, 0);
    stage(b, 2, "lin_proj");
}

// QSA indexer: cache the block's raw and pooled keys; once a token sees more than top_pools pools, select its pools.
// Fills the QSA fields of the attention params.
static void encode_indexer(pass *b, int il, ATT *att) {
    gpu *g = b->g; metalmoe *m = b->m; const layer *l = &m->L[il]; const soffs *so = &g->so[il]; int T = b->T;
    uint32_t kp = l->compress, top = m->idx_top_k / kp, NH = m->idx_n_head, D = m->idx_dim;
    uint32_t j_lo = (uint32_t)b->pos0 / kp, j_hi = (uint32_t)(b->pos0 + T) / kp;   // pools completed by this block
    // selection is discrete, like the router: f32 activations
    concurrent(b);   // reads cur, like wq/wk/wv before it
    matmul_f32(b, &l->idx_k, g->cur, g->kri, T, 0, 0, 0);
    concurrent(b);
    matmul_f32(b, &l->idx_q, g->cur, g->qi, T, 0, 0, 0);
    IDX p = { .T = T, .pos0 = b->pos0, .NH = NH, .D = D, .n_rot = m->n_rot, .kpool = kp, .top_pools = top, .nw = g->nw,
              .kr_off = g->kri, .q_off = g->qi, .qn_off = so->iqn, .kn_off = so->ikn, .sc_stride = g->nw * 32, .j_lo = j_lo,
              .eps = m->eps, .base = m->rope_base };
    bind(b, 0, g->act); bind(b, 1, g->S); bind(b, 2, g->ikr[il]); ARGS(b, 3, p); bind(b, 4, g->ikp[il]); bind(b, 5, g->mpos);
    run(b, g->idx_prep, T * (NH + 1), D);
    if (j_hi > j_lo) run(b, g->idx_pool, j_hi - j_lo, D);
    att->kpool = kp; att->top_pools = top;
    if (j_hi > top) {
        bind(b, 1, g->ikp[il]); bind(b, 2, g->sc); bind(b, 4, g->sel);
        run(b, g->idx_select, T, 1024);
        att->use_sel = 1;
    }
}

// Full attention: cur -> blk. Projections, q/k norm + rope (K/V into the cache), indexer, attention, output projection.
static void encode_attention(pass *b, int il) {
    gpu *g = b->g; metalmoe *m = b->m; const layer *l = &m->L[il]; const soffs *so = &g->so[il]; int T = b->T;
    matmul(b, &l->wq, g->cur, g->qf, T, 0, 0, 0);
    concurrent(b);
    matmul(b, &l->wk, g->cur, g->kraw, T, 0, 0, 0);
    concurrent(b);
    matmul(b, &l->wv, g->cur, g->vraw, T, 0, 0, 0);
    stage(b, 5, "attn_proj");
    ATT p = { .D = m->head_dim, .NH = m->n_head, .NKV = m->n_head_kv, .n_rot = m->n_rot, .pos0 = b->pos0, .T = T,
              .qf_off = g->qf, .k_off = g->kraw, .v_off = g->vraw, .q_off = g->q, .gate_off = g->gt, .att_off = g->att,
              .qn_off = so->qn, .kn_off = so->kn, .eps = m->eps, .base = m->rope_base, .kpool = 1, .nw = g->nw,
              .n_split = 1, .part_off = g->attp };
    if (l->compress > 0) { encode_indexer(b, il, &p); stage(b, 11, "indexer"); }
    bind(b, 0, g->act); bind(b, 1, g->S); bind(b, 2, g->kc[il]); bind(b, 3, g->vc[il]); ARGS(b, 4, p);
    bind_at(b, 5, g->act, (size_t)g->qh * 4); bind(b, 6, g->mpos);
    run(b, g->kv_q8 ? g->attn_prep_q8 : g->attn_prep, T * (m->n_head + m->n_head_kv), m->head_dim);
    bind(b, 1, g->kc[il]); bind(b, 2, g->vc[il]); ARGS(b, 3, p); bind(b, 5, g->sel);
    int G = m->n_head / m->n_head_kv;
    if (g->tensor_mm && T > MV_MAX_T && m->head_dim == 256 && G <= 32) {   // fa: 32 rows = 32/G tokens x G heads
        int QT = 32 / G;
        // gathering only the selected pools pays once the masked dense walk covers > 4x the budget (measured: slower at 6k, faster at 12k)
        // METALMOE_FA_DENSE: always the masked dense walk (tests/sparse_cmp compares the two)
        bool sparse = p.use_sel && (uint32_t)(b->pos0 + T) / p.kpool > 4 * p.top_pools && !getenv("METALMOE_FA_DENSE");
        bind_at(b, 4, g->act, (size_t)g->qh * 4);
        kpipe fa = g->kv_q8 ? (sparse ? g->fa_sparse_q8 : g->fa_q8) : (sparse ? g->fa_sparse : g->fa);
        run(b, fa, (NSUInteger)((T + QT - 1) / QT) * m->n_head_kv, 128);
    } else {   // QT query tokens share each K/V tile: 32 * (NH/NKV) * QT threads <= 1024
        int QT = T >= 4 && 32 * G * 4 <= 1024 ? 4 : 1;
        // split-K: NKV threadgroups alone leave most of the GPU idle at long context
        uint32_t mx = att_split_max < ATT_SPLIT_CAP ? att_split_max : ATT_SPLIT_CAP;
        p.split_keys = att_split_keys; p.split_max = mx;
        p.n_split = T <= MV_MAX_T ? att_splits(b->pos0, T, QT, 0, att_split_keys, mx) : 1;
        ARGS(b, 3, p);
        run(b, g->kv_q8 ? g->attn_q8 : g->attn, (NSUInteger)((T + QT - 1) / QT) * m->n_head_kv * p.n_split, 32 * G * QT);
        if (p.n_split > 1) run(b, g->attn_merge, T * m->n_head, m->head_dim);
    }
    stage(b, 6, "attn");
    matmul(b, &l->wo, g->att, g->blk, T, 0, 0, 0);
    stage(b, 5, "attn_proj");
}

// MoE: cur -> blk. Router top-K, routed experts (SwiGLU), shared expert with its sigmoid gate, weighted sum.
static void encode_moe(pass *b, int il) {
    gpu *g = b->g; metalmoe *m = b->m; const layer *l = &m->L[il]; int T = b->T;
    uint32_t E = m->n_embd, K = m->n_expert_used, FF = m->n_ff_exp, NE = m->n_expert;
    // decode: four levels of independent matvecs instead of twelve serial dispatches; the shared expert hides under
    // the router and the routed experts
    matmul_f32(b, &l->gate_inp, g->cur, g->lg, T, 0, 0, 0);   // router: half activations flip near-tie picks
    concurrent(b);
    int sh_glu = glu_run(b, &l->gate_shexp, &l->up_shexp, g->cur, g->sa, 0, -1, 0);
    if (!sh_glu) {
        matmul(b, &l->gate_shexp, g->cur, g->sa, T, 0, 0, 0);
        concurrent(b); matmul(b, &l->up_shexp, g->cur, g->sb, T, 0, 0, 0);
    }
    W gs = l->gate_inp_shexp; gs.ne1 = 1;   // the shared-expert gate: one output
    concurrent(b); matmul(b, &gs, g->cur, g->sg, T, 0, 1, 0);
    // expert cache prefetch: the next layer's router on this layer's input guesses its picks (pre-gating);
    // not in shadow-mode decode, which does not prefetch
    int c = g->ec && il < m->n_layer, pf = c && il + 1 < m->n_layer && !(g->shadow && T * K <= SHADOW_LOAD_MAX);
    if (pf) { concurrent(b); matmul_f32(b, &m->L[il + 1].gate_inp, g->cur, g->lg2, T, 0, 0, 0); }
    MOE p = { .NE = NE, .K = K, .E = E, .FF = FF, .T = T, .lg_off = g->lg, .ids_off = g->i_ids, .w_off = g->w,
              .a_off = g->ea, .b_off = g->eb, .n_ab = T * K * FF, .eo_off = g->eo, .sh_off = g->sh, .sg_off = g->sg,
              .out_off = g->blk, .list_off = g->i_list, .cnt_off = g->i_cnt, .list_stride = T_MAX,
              .mg_pos = il < m->n_layer ? (uint32_t)b->pos0 : ~0u, .layer = il };
    if (!sh_glu) {
        MOE ps = p; ps.a_off = g->sa; ps.b_off = g->sb; ps.n_ab = T * m->n_ff_shexp;
        bind(b, 0, g->act); ARGS(b, 1, ps);
        grid(b, g->swiglu, T * m->n_ff_shexp);
    }
    bind(b, 0, g->act); bind(b, 1, g->I); ARGS(b, 2, p); bind(b, 3, g->rmg); bind(b, 4, g->ecnt);
    if (!sh_glu) concurrent(b);   // fused: router_topk waits only on the router logits (barrier after the matvecs)
    run(b, g->router_topk, T, 256);
    if (pf) {
        MOE pp = p; pp.lg_off = g->lg2; pp.ids_off = g->i_pred; pp.w_off = g->w2; pp.mg_pos = ~0u;
        ARGS(b, 2, pp);
        concurrent(b); run(b, g->router_topk, T, 256);
    }
    if (T > MV_MAX_T) {   // per-expert entry lists; for mh also their packed row offsets
        bind(b, 0, g->I); ARGS(b, 1, p);
        run(b, g->moe_lists, NE, 1024);
        if (g->tensor_mm) { ARGS(b, 2, g->i_offs); ARGS(b, 3, g->i_prow); run(b, g->moe_offs, 1, NE); }
    }
    stage(b, 7, "router");
    uint32_t tbl = g->i_tbl + il * NE;   // cached experts: wait until the loader thread has this layer's picks
    if (c) b->e = ecache_handshake(g, b->cb, b->e, il, T * K, pf);
    const W *sw = c && g->shadow && T * K <= SHADOW_LOAD_MAX ? g->sw[il] : NULL;   // prefill: every pick gets a slot
    int ex_glu = !sw && glu_run(b, &l->gate_exps, &l->up_exps, g->cur, g->ea, 1, c ? 0 : -1, tbl);
    if (!ex_glu) {
        matmul_exp(b, &l->gate_exps, g->cur, g->ea, E, K, FF, c ? 0 : -1, tbl, sw ? &sw[0] : NULL);
        concurrent(b); matmul_exp(b, &l->up_exps, g->cur, g->eb, E, K, FF, c ? 1 : -1, tbl, sw ? &sw[1] : NULL);
    }
    concurrent(b); matmul(b, &l->down_shexp, g->sa, g->sh, T, 0, 0, 0);
    if (!ex_glu) {
        bind(b, 0, g->act); ARGS(b, 1, p);
        grid(b, g->swiglu, T * K * FF);
    }
    matmul_exp(b, &l->down_exps, g->ea, g->eo, FF, 1, E, c ? 2 : -1, tbl, sw ? &sw[2] : NULL);
    stage(b, 8, "experts");
    bind(b, 0, g->act); ARGS(b, 1, p);
    grid(b, g->moe_sum, T * E);
}

// ---------------------------------------------------------------- multi-token prediction
// The nextn layer over n entries at positions pos0..: entry i = (target residual streams h[i] at h_off, token I[i_tok + i]),
// predicting the token after that one. Streams = eh_proj([enorm(embed(token)), hnorm(h[s])]) per stream, then the layer
// L[n_layer] (attention with its own caches, MoE), the hc_head mix and the shared output head: logits of the last entry
// into mtp_logits. Uses the block scratch, so the target block's own head must be encoded before it.
static void encode_mtp(pass *b, uint32_t h_off, int n, int pos0, uint32_t tok_off) {
    gpu *g = b->g; metalmoe *m = b->m; int il = m->n_layer, T0 = b->T, P0 = b->pos0; const layer *l = &m->L[il];
    uint32_t E = m->n_embd, H = m->hc, res = g->res;
    b->T = n; b->pos0 = pos0; b->ckpt = 0;
    g->res = g->mres;   // the layer's own streams: the target's rows stay in res for later entries
    wchunk *c = chunk_of(g, &m->tok_embd);
    if (m->tok_embd.type != T_Q8_0) { fprintf(stderr, "MTP: token_embd must be q8_0\n"); exit(1); }
    MTPP mp = { .w_off = (uint64_t)((const uint8_t *)m->tok_embd.d - c->base), .E = E, .H = H, .T = n,
                .row_bytes = (uint32_t)row_bytes(T_Q8_0, E), .tok_off = tok_off, .e_off = g->cur, .en_off = g->blk,
                .hn_off = g->xn, .cat_off = g->qf };
    bind(b, 0, c->buf); bind(b, 1, g->act); bind(b, 2, g->I); ARGS(b, 3, mp);
    grid(b, g->embed_q8_0, n * E / 32);
    HC he = hc_params(b); he.H = 1; he.res_off = g->cur; he.xn_off = g->blk; he.g_off = g->s_enorm;
    bind(b, 0, g->act); bind(b, 1, g->S); ARGS(b, 2, he);
    run(b, g->hc_norm, n, 256);
    HC hh = hc_params(b); hh.res_off = h_off; hh.g_off = g->s_hnorm;
    ARGS(b, 2, hh); concurrent(b);
    run(b, g->hc_norm, n * H, 256);
    bind(b, 0, g->act); ARGS(b, 1, mp);
    grid(b, g->mtp_concat, n * H * 2 * E);
    matmul(b, &m->mtp_eh, g->qf, g->res, n * H, 0, 0, 0);
    hc_mix(b, g->so[il].hc_attn_norm, &l->hc_attn_down_inject, &l->hc_attn_up, 0);
    encode_attention(b, il);
    hc_mix(b, g->so[il].hc_ffn_norm, &l->hc_ffn_down_inject, &l->hc_ffn_up, 1);
    encode_moe(b, il);
    hc_mix(b, g->s_head_norm, &m->mtp_head_down, &m->mtp_head_up, 1);
    matmul(b, &m->output, g->cur + (uint32_t)(n - 1) * E, g->mtp_logits, 1, 0, 0, 0);
    b->T = T0; b->pos0 = P0; g->res = res;
}

// ---------------------------------------------------------------- one block of T tokens
// ---------------------------------------------------------------- images
int metalmoe_add_image(metalmoe *m, float *embd, int nx, int ny) {
    if (m->img_pad < 0 || nx < 1 || ny < 1) { free(embd); return -1; }
    struct qimage *a = realloc(m->img, (m->n_img + 1) * sizeof *a);
    if (!a) { free(embd); return -1; }
    m->img = a;
    m->img[m->n_img++] = (struct qimage){ .embd = embd, .n = nx * ny, .nx = nx, .pos = -1 };
    return 0;
}
void metalmoe_clear_images(metalmoe *m) {
    int k = 0;
    for (int i = 0; i < m->n_img; i++)
        if (m->img[i].pos < 0) free(m->img[i].embd); else m->img[k++] = m->img[i];
    m->n_img = k;
}
// images evaluated at cells >= n: the caller is about to overwrite them
static void drop_images(metalmoe *m, int n) {
    int k = 0;
    for (int i = 0; i < m->n_img; i++)
        if (m->img[i].pos >= n) free(m->img[i].embd); else m->img[k++] = m->img[i];
    m->n_img = k;
}
// The image whose embedding cell p (token tok) takes: the one evaluated there before (a replay), else at the start of
// a run of image_pad the next image not evaluated yet. NULL: a text cell.
static struct qimage *image_at(metalmoe *m, int p, int32_t tok, int start, uint32_t t) {
    if (tok != m->img_pad) return NULL;
    for (int i = 0; i < m->n_img; i++) if (m->img[i].pos >= 0 && p >= m->img[i].pos && p < m->img[i].pos + m->img[i].n) return &m->img[i];
    if (!start) return NULL;
    for (int i = 0; i < m->n_img; i++) if (m->img[i].pos < 0) { m->img[i].pos = p; m->img[i].t = t; return &m->img[i]; }
    return NULL;
}

// CPU side of a block starting at m->n_past: embedding rows and PLE gathers into stg[slot] (they only need token ids),
// M-RoPE positions into mpos. Image cells take their image's rows and (t, t + y, t + x); a text cell continues one past
// the largest component of the cell before it.
static void gather_block(metalmoe *m, const int32_t *toks, int T, int slot) {
    gpu *g = m->gpu;
    const float **src = malloc((size_t)T * sizeof *src);
    uint32_t *mp = g->mpos.contents;
    for (int t = 0, p = m->n_past; t < T; t++, p++) {
        uint32_t *q = mp + 4 * (size_t)p, *pr = q - 4;
        uint32_t nt = p ? (pr[0] > pr[1] ? pr[0] : pr[1]) : 0;
        nt = p ? (nt > pr[2] ? nt : pr[2]) + 1 : 0;
        int start = p == 0 || (t ? toks[t - 1] : m->tokens[p - 1]) != m->img_pad;
        struct qimage *im = image_at(m, p, toks[t], start, nt);
        src[t] = NULL;
        if (im) {
            int i = p - im->pos;
            q[0] = im->t; q[1] = im->t + i / im->nx; q[2] = im->t + i % im->nx;
            src[t] = im->embd + (size_t)i * m->n_embd;
        } else q[0] = q[1] = q[2] = nt;
        q[3] = 0;
    }
    struct timespec t0_; clock_gettime(CLOCK_MONOTONIC, &t0_);
    int E = m->n_embd, H = m->hc, HD = E * H, pos0 = m->n_past;
    float *res = g->stg[slot].contents, *emb = res + (size_t)T_MAX * HD;
    size_t rb = row_bytes(m->tok_embd.type, E);
    int NH = m->ple_n_heads, D = m->ple_head_dim;
    for (int t = 0; t < T; t++) m->tokens[pos0 + t] = toks[t];
    uint64_t *rows = malloc((size_t)T * NH * sizeof *rows);
    for (int t = 0; t < T; t++) ple_rows(m, pos0 + t, rows + (size_t)t * NH);
    // one task per (token, PLE head) plus one per embedding row: the PLE rows are random reads in an 11.5 GB mmap,
    // and their page faults only overlap when issued from different threads (decode: 1.4 -> 0.3 ms)
    dispatch_apply((size_t)T * (NH + 1), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        size_t t = i / (NH + 1), h = i % (NH + 1);
        if (h < (size_t)NH) { ple_head(m, rows[t * NH + h], emb + (t * NH + h) * D); return; }
        float *r = res + t * HD;
        if (src[t]) memcpy(r, src[t], E * sizeof(float));
        else dequant_row(m->tok_embd.type, (const uint8_t *)m->tok_embd.d + (size_t)toks[t] * rb, r, E);
        for (int s = 1; s < H; s++) memcpy(r + s * E, r, E * sizeof(float));
    });
    free(rows); free(src);
    struct timespec t1_; clock_gettime(CLOCK_MONOTONIC, &t1_);
    if (getenv("METALMOE_PROF")) fprintf(stderr, "gather T=%d: %.1f ms\n", T, (t1_.tv_sec - t0_.tv_sec) * 1e3 + (t1_.tv_nsec - t0_.tv_nsec) * 1e-6);
}

// gather_block on other threads while this one encodes: the block reads stg only when the GPU runs it.
// Wait (gather_wait) before the commit and before n_past moves.
static dispatch_group_t gather_async(metalmoe *m, const int32_t *toks, int T, int slot) {
    dispatch_group_t gr = dispatch_group_create();
    dispatch_group_async(gr, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ gather_block(m, toks, T, slot); });
    return gr;
}
static void gather_wait(dispatch_group_t gr) { if (gr) dispatch_group_wait(gr, DISPATCH_TIME_FOREVER), dispatch_release(gr); }   // no ARC here

// Encodes the block into b (T, pos0, ckpt set by the caller) up to its logits, leaving the encoder open.
// pend: first the MTP entry still pending for the previous block's last position, with token I[i_tok + 2 T_MAX]
// (before the block overwrites the residual rows it reads), so plain decode keeps the MTP cache complete.
static id<MTLCommandBuffer> encode_block_open(metalmoe *m, pass *bp, int slot, int n_logits, int pend) {
    gpu *g = m->gpu; pass b = *bp; int T = b.T;
    for (int t = 0; t < T; t++) {   // router record: margin +inf (min over the layers), empty route signature
        uint32_t *r = (uint32_t *)g->rmg.contents + 2 * (b.pos0 + t); r[0] = 0x7f800000; r[1] = 0;
    }
    size_t HD = (size_t)m->n_embd * m->hc, ne = (size_t)m->ple_n_heads * m->ple_head_dim;
    b.cb = [g->cq commandBuffer];
    if (pend) {
        pass pb = b; pb.e = new_encoder(b.cb);
        encode_mtp(&pb, g->res + (uint32_t)((g->last_T - 1) * HD), 1, b.pos0 - 1, g->i_tok + 2 * T_MAX);
        [pb.e endEncoding];
    }
    id<MTLBlitCommandEncoder> bl = [b.cb blitCommandEncoder];
    [bl copyFromBuffer:g->stg[slot] sourceOffset:0 toBuffer:g->act destinationOffset:(size_t)g->res * 4 size:T * HD * 4];
    [bl copyFromBuffer:g->stg[slot] sourceOffset:T_MAX * HD * 4 toBuffer:g->act destinationOffset:(size_t)g->emb * 4 size:T * ne * 4];
    [bl endEncoding];
    b.e = new_encoder(b.cb);
    for (int il = 0; il < m->n_layer; il++) {
        layer *l = &m->L[il]; soffs *so = &g->so[il];
        if (l->ple) {
            if (il > 0) hc_combine(&b);
            encode_ple(&b, il);
        }
        stage(&b, 0, "ple");
        hc_mix(&b, so->hc_attn_norm, &l->hc_attn_down_inject, &l->hc_attn_up, il > 0 && !l->ple);
        stage(&b, 1, "hc");
        if (l->recurrent) encode_deltanet(&b, il); else encode_attention(&b, il);
        ablate(&b, il);
        hc_mix(&b, so->hc_ffn_norm, &l->hc_ffn_down_inject, &l->hc_ffn_up, 1);
        stage(&b, 1, "hc");
        encode_moe(&b, il);
        ablate(&b, il);
        stage(&b, 9, "shexp_sum");
    }
    hc_mix(&b, g->s_out_norm, &m->out_hc_down, &m->out_hc_up, 1);
    if (n_logits) matmul(&b, &m->output, g->cur + (uint32_t)(T - n_logits) * m->n_embd, g->logits, n_logits, 0, 0, 0);
    stage(&b, 10, "head");
    *bp = b;
    return b.cb;
}

// GPU side: encode and commit the block gathered in stg[slot]; advances n_past. The caller waits on the returned buffer.
// ckpt: see pass. n_logits: logits of the last n_logits tokens (<= MV_MAX_T), rows of logits.
// n_mtp: then the MTP layer over entries 0..n_mtp-1 of the block, tokens I[i_tok + slot * T_MAX ..] (set by the caller).
static id<MTLCommandBuffer> encode_block(metalmoe *m, int T, int slot, int ckpt, int n_logits, int n_mtp, int pend,
                                         dispatch_group_t gr) {
    gpu *g = m->gpu;
    pass b = { .m = m, .g = g, .T = T, .pos0 = m->n_past, .ckpt = ckpt };
    encode_block_open(m, &b, slot, n_logits, pend);
    if (n_mtp > 0) encode_mtp(&b, g->res, n_mtp, b.pos0, g->i_tok + slot * T_MAX);
    [b.e endEncoding];
    gather_wait(gr);
    [b.cb commit];
    m->n_past += T; g->last_T = T;
    return b.cb;
}

static int gpu_failed, fail_next;
static gpu *cur_gpu;   // for finish(): the engine whose expert-cache handshakes to drop after a failure   // fail_next: test hook, the next finished command buffer counts as failed
void metalmoe_gpu_fail_next(void) { fail_next = 1; }
static int finish(id<MTLCommandBuffer> cb) {
    [cb waitUntilCompleted];
    gpu_busy += cb.GPUEndTime - cb.GPUStartTime; n_blocks++;   // the whole block only when not profiling
    if (cb.status != MTLCommandBufferStatusError && !fail_next) return 0;
    if (fail_next) fail_next = 0;
    else fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String);
    gpu_failed = 1;
    if (cur_gpu) ecache_release(cur_gpu);
    return -1;
}

static void mtp_tokens(metalmoe *m, const int32_t *toks, int n, int slot) {
    gpu *g = m->gpu;
    if (m->has_mtp && n > 0) memcpy((int32_t *)g->I.contents + g->i_tok + slot * T_MAX, toks, n * sizeof *toks);
}

// Evaluate n tokens in blocks of T_MAX; returns the logits after the last one.
// Block i+1 is gathered on the CPU while the GPU runs block i; slot i % 2 is reused only after block i - 1 completed.
static float *eval_once(metalmoe *m, const int32_t *toks, int n) {
    if (n <= 0 || m->n_past + n > m->n_ctx) return NULL;
    for (int i = 0; i < n; i++) if (toks[i] < 0 || toks[i] >= m->n_vocab) return NULL;   // they index token_embd
    gpu *g = m->gpu;
    // the remainder block goes first: its gather cannot overlap anything, the full blocks' gathers overlap the GPU
    int first = n - (n - 1) / T_MAX * T_MAX;
    // with MTP, entry i = (row i, token i + 1) of each block; the last position's entry waits for the next token
    #define BLOCK(j0, T, slot, pend, gr) (mtp_tokens(m, toks + (j0) + 1, (j0) + (T) < n ? (T) : (T) - 1, slot), \
        encode_block(m, T, slot, 0, 1, m->has_mtp ? ((j0) + (T) < n ? (T) : (T) - 1) : 0, pend, gr))
    int pend = g->mtp_pending;   // the previous call's last position: its MTP entry takes toks[0]
    if (pend) ((int32_t *)g->I.contents)[g->i_tok + 2 * T_MAX] = toks[0];
    g->mtp_pending = 0;
    id<MTLCommandBuffer> cur = BLOCK(0, first, 0, pend, gather_async(m, toks, first, 0));
    for (int j = first, k = 1; ; j += T_MAX, k++) {
        id<MTLCommandBuffer> next = nil;
        if (j < n) {
            gather_block(m, toks + j, T_MAX, k & 1);
            next = BLOCK(j, T_MAX, k & 1, 0, NULL);
        }
        if (finish(cur)) { if (next) [next waitUntilCompleted]; return NULL; }
        if (!next) break;
        cur = next;
    }
    #undef BLOCK
    g->mtp_pending = m->has_mtp;
    return (float *)g->act.contents + g->logits;
}

// A failed command buffer leaves the state half-updated (positions advanced, recurrent states partly written).
// Rebuild it from the token history: reset, then prefill positions 0 .. p0. 0 on success; else the state is empty.
// Image cells replay from their image: one restored from a snapshot has none here, and the state is dropped instead.
static int recover(metalmoe *m, int p0) {
    for (int p = 0; p < p0; p++) {
        if (m->tokens[p] != m->img_pad) continue;
        int i = 0;
        while (i < m->n_img && !(m->img[i].pos >= 0 && p >= m->img[i].pos && p < m->img[i].pos + m->img[i].n)) i++;
        if (i == m->n_img) { fprintf(stderr, "GPU recovery: image cells without their image, state dropped\n"); metalmoe_gpu_reset(m); return -1; }
    }
    fprintf(stderr, "GPU recovery: replaying %d positions\n", p0);
    int32_t *hist = malloc((p0 + 1) * sizeof *hist);
    if (!hist) { metalmoe_gpu_reset(m); return -1; }
    memcpy(hist, m->tokens, p0 * sizeof *hist);
    metalmoe_gpu_reset(m);
    int ok = p0 == 0 || eval_once(m, hist, p0) != NULL;
    free(hist);
    if (!ok) metalmoe_gpu_reset(m);
    return ok ? 0 : -1;
}

// One retry after a recovery; a second failure returns NULL with the state back at the caller's position.
float *metalmoe_eval_gpu(metalmoe *m, const int32_t *toks, int n) {
    int p0 = m->n_past;
    drop_images(m, p0);
    cur_gpu = m->gpu;
    for (int attempt = 0; attempt < 2; attempt++) {
        gpu_failed = 0;
        float *r = eval_once(m, toks, n);
        if (r || !gpu_failed || recover(m, p0)) return r;
    }
    return NULL;
}

float *metalmoe_step_gpu(metalmoe *m, int32_t token) { return metalmoe_eval_gpu(m, &token, 1); }

void metalmoe_set_sampling(metalmoe *m, float temp, float min_p, int top_k, float top_p, uint64_t seed) {
    gpu *g = m->gpu;
    if (g) g->temp = temp, g->min_p = min_p, g->top_k = top_k, g->top_p = top_p, g->seed = seed;
}

// MTP over the last n positions of the previous block (its residual rows are still in res): entry i takes token next[i].
// Returns the logits of the last entry (its draft for the position after it).
float *metalmoe_mtp_eval(metalmoe *m, const int32_t *next, int n) {
    gpu *g = m->gpu;
    if (!m->has_mtp || n < 1 || n > g->last_T) return NULL;
    for (int i = 0; i < n; i++) if (next[i] < 0 || next[i] >= m->n_vocab) return NULL;
    memcpy((int32_t *)g->I.contents + g->i_tok, next, n * sizeof *next);
    pass b = { .m = m, .g = g, .T = n, .pos0 = m->n_past - n };
    b.cb = [g->cq commandBuffer]; b.e = new_encoder(b.cb);
    encode_mtp(&b, g->res + (uint32_t)(g->last_T - n) * m->n_embd * m->hc, n, m->n_past - n, g->i_tok);
    [b.e endEncoding]; [b.cb commit];
    if (finish(b.cb)) return NULL;
    g->mtp_pending = 0;
    return (float *)g->act.contents + g->mtp_logits;
}

// the token at position pos: greedy, or sampled as metalmoe_sample does (metalmoe_set_sampling)
static void argmax_gpu(pass *b, uint32_t x_off, uint32_t out_off, int pos) {
    gpu *g = b->g;
    AMX p = { .x_off = x_off, .n = (uint32_t)b->m->n_vocab, .out_off = out_off, .inv_temp = g->temp > 0 ? 1.0f / g->temp : 0,
              .cut = g->min_p > 0 ? logf(g->min_p) : -INFINITY,
              .s0 = (uint32_t)g->seed, .s1 = (uint32_t)(g->seed >> 32), .pos = (uint32_t)pos,
              .top_k = g->top_k > 0 ? (uint32_t)g->top_k : 0, .top_p = g->top_p > 0 && g->top_p < 1 ? g->top_p : 1 };
    bind(b, 0, b->g->act); bind(b, 1, b->g->I); ARGS(b, 2, p);
    run(b, b->g->argmax_row, 1, 1024);
}

// the recurrent states back to the checkpoint the last verify block saved after its token t
static void restore_ckpt(metalmoe *m, id<MTLCommandBuffer> cb, int t) {
    gpu *g = m->gpu;
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    for (int il = 0; il < m->n_layer; il++) if (m->L[il].recurrent) {
        size_t nc = g->conv_state[il].length, ns = g->ssm_state[il].length;
        [bl copyFromBuffer:g->ck_conv[il] sourceOffset:t * nc toBuffer:g->conv_state[il] destinationOffset:0 size:nc];
        [bl copyFromBuffer:g->ck_ssm[il] sourceOffset:t * ns toBuffer:g->ssm_state[il] destinationOffset:0 size:ns];
    }
    [bl copyFromBuffer:g->ck_hist sourceOffset:t * g->hist.length toBuffer:g->hist destinationOffset:0 size:g->hist.length];
    [bl endEncoding];
}

// n-gram drafts: what followed the latest earlier occurrence of the last NGRAM_N tokens (tok last), up to kmax tokens,
// ending at an end token. Text the model copies (code, files, earlier turns) is predicted many tokens ahead.
enum { NGRAM_N = 3 };
static int ngram_draft(metalmoe *m, int32_t tok, int32_t *d, int kmax) {
    const int32_t *h = m->tokens; int n = m->n_past;
    for (int j = n - NGRAM_N; j >= 0; j--) {   // h[j ..] == h[n - N + 1 ..], tok
        if (h[j + NGRAM_N - 1] != tok || memcmp(h + j, h + n - NGRAM_N + 1, (NGRAM_N - 1) * sizeof *h)) continue;
        int k = 0;
        while (k < kmax && j + NGRAM_N + k < n && !(k && tok_is_eog(metalmoe_tok(m), d[k - 1]))) d[k] = h[j + NGRAM_N + k], k++;
        if (k >= 2) return k;   // one draft: the MTP's does as well
    }
    return 0;
}

// N-gram step: verify [tok, d[0..k)] in one block (k < MV_MAX_T: the matvec path), the target's pick on every row,
// the MTP entries of rows 0..k-1 with the drafts. Keeps the drafts up to the first pick that differs, then that pick:
// the same samples as plain decoding, as in spec_once. The block checkpoints the recurrent state after each row but
// the last; a partial acceptance restores the one after the last kept row. The MTP entry of that row stays pending
// (spec_once or the next eval runs it, from its residual rows, still in res).
static int ngram_once(metalmoe *m, int32_t tok, const int32_t *d, int k, int32_t *out) {
    gpu *g = m->gpu; int V = m->n_vocab, T = k + 1;
    uint32_t so = g->i_tok + T_MAX;
    int32_t *sp = (int32_t *)g->I.contents + so, blk[MV_MAX_T] = { tok };
    memcpy(blk + 1, d, k * sizeof *d);
    memcpy(sp, d, k * sizeof *d);   // the MTP entries' tokens; the picks go to sp[MV_MAX_T ..]
    int pend = g->mtp_pending;
    if (pend) ((int32_t *)g->I.contents)[g->i_tok + 2 * T_MAX] = tok;
    g->mtp_pending = 0;
    dispatch_group_t gr = gather_async(m, blk, T, 0);
    pass b = { .m = m, .g = g, .T = T, .pos0 = m->n_past, .ckpt = T - 1 };
    b.cb = encode_block_open(m, &b, 0, T, pend);
    for (int i = 0; i < T; i++) { if (i) concurrent(&b); argmax_gpu(&b, g->logits + i * V, so + MV_MAX_T + i, b.pos0 + i + 1); }
    encode_mtp(&b, g->res, k, b.pos0, so);
    [b.e endEncoding]; gather_wait(gr); [b.cb commit];
    m->n_past += T; g->last_T = T;
    if (finish(b.cb)) return -1;
    int a = 0;
    while (a < k && sp[MV_MAX_T + a] == d[a]) out[a] = d[a], a++;
    out[a] = sp[MV_MAX_T + a];
    if (a < k) {   // back to the state after the last kept row
        m->n_past = b.pos0 + a + 1; g->last_T = a + 1;
        b.cb = [g->cq commandBuffer];
        restore_ckpt(m, b.cb, a);
        [b.cb commit];
        if (finish(b.cb)) return -1;
    }
    g->mtp_pending = 1;
    return a + 1;
}

// Speculative step: verify [tok, draft] in one block, keep the draft if the target's pick agrees. With sampling the
// picks are Gumbel-max samples keyed by position, the draft uses the same noise: the emitted token is always the
// target's sample, so a draft d is kept with probability p(d) and a rejection yields p without d, as in
// speculative sampling, and the tokens equal plain decoding with metalmoe_sample and the same seed.
// One command buffer when the draft holds: the verify block, its greedy picks on the GPU, then the MTP entries
// (row 0, draft) and (row 1, pick 1) assuming acceptance, and the next draft. A rejection rolls the recurrent state
// back to the checkpoint after tok and reruns the MTP on (row 0, pick 0). Spec slots s = I + i_tok + T_MAX:
// s[0] the draft, s[1] pick of row 1, s[2] pick of row 0, s[3] the next draft (the MTP reads its tokens from s[0..]).
static int spec_once(metalmoe *m, int32_t tok, int32_t *out) {
    gpu *g = m->gpu; int V = m->n_vocab;
    if (!m->has_mtp || m->n_past + 2 > m->n_ctx || tok < 0 || tok >= m->n_vocab) return -1;
    int32_t d[MV_MAX_T - 1];
    int k = m->n_past + MV_MAX_T <= m->n_ctx && !getenv("METALMOE_NO_NGRAM") ? ngram_draft(m, tok, d, MV_MAX_T - 1) : 0;
    if (k) return ngram_once(m, tok, d, k, out);
    if (g->mtp_pending) {   // the entry of the last evaluated position, with tok
        float *lg = metalmoe_mtp_eval(m, &tok, 1);
        if (!lg) return -1;
        g->draft = metalmoe_sample(lg, V, g->temp, g->min_p, g->top_k, g->top_p, g->seed, m->n_past + 1);
    }
    uint32_t so = g->i_tok + T_MAX;
    int32_t *sp = (int32_t *)g->I.contents + so, blk[2] = { tok, g->draft };
    sp[0] = g->draft;
    dispatch_group_t gr = gather_async(m, blk, 2, 0);
    pass b = { .m = m, .g = g, .T = 2, .pos0 = m->n_past, .ckpt = 1 };
    b.cb = encode_block_open(m, &b, 0, 2, 0);
    argmax_gpu(&b, g->logits, so + 2, b.pos0 + 1);
    concurrent(&b); argmax_gpu(&b, g->logits + V, so + 1, b.pos0 + 2);
    encode_mtp(&b, g->res, 2, b.pos0, so);
    argmax_gpu(&b, g->mtp_logits, so + 3, b.pos0 + 3);
    [b.e endEncoding]; gather_wait(gr); [b.cb commit];
    m->n_past += 2; g->last_T = 2;
    if (finish(b.cb)) return -1;
    int n = 2;
    if (sp[2] == blk[1]) { out[0] = blk[1]; out[1] = sp[1]; }
    else {   // rejected: back to the state after tok, MTP entry (row 0, pick 0)
        out[0] = sp[0] = sp[2]; n = 1;
        m->n_past--;
        b.cb = [g->cq commandBuffer];
        restore_ckpt(m, b.cb, 0);
        b.e = new_encoder(b.cb); b.ckpt = 0;
        encode_mtp(&b, g->res, 1, b.pos0, so);
        argmax_gpu(&b, g->mtp_logits, so + 3, b.pos0 + 2);
        [b.e endEncoding]; [b.cb commit];
        if (finish(b.cb)) return -1;
    }
    g->draft = sp[3];
    return n;
}

// As metalmoe_eval_gpu: after a GPU failure, rebuild the state up to tok's position and retry once.
int metalmoe_spec_next(metalmoe *m, int32_t tok, int32_t out[METALMOE_SPEC_MAX]) {
    int p0 = m->n_past;
    cur_gpu = m->gpu;
    for (int attempt = 0; attempt < 2; attempt++) {
        gpu_failed = 0;
        int r = spec_once(m, tok, out);
        if (r >= 0 || !gpu_failed || recover(m, p0)) return r;
    }
    return -1;
}

float metalmoe_gpu_router_margin(const metalmoe *m, int pos, uint32_t *route) {
    gpu *g = m->gpu;
    if (!g || pos < 0 || pos >= m->n_ctx) { if (route) *route = 0; return INFINITY; }
    const uint32_t *r = (const uint32_t *)g->rmg.contents + 2 * pos;
    if (route) *route = r[1];
    return ((const float *)r)[0];
}

uint32_t *metalmoe_gpu_expert_counts(metalmoe *m) { gpu *g = m->gpu; return g ? g->ecnt.contents : NULL; }

void *metalmoe_gpu_swap(metalmoe *m, void *g) { void *o = m->gpu; m->gpu = g; return o; }
