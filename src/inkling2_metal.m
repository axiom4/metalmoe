// Metal forward pass for Inkling 2 (inkling2_loop). Host side: the Inkling kernels are in src/kernels/inkling2.metal,
// the matmuls (matmul.metal) and expert lists (moe.metal) are shared with Qwen4. Same order of operations as ink2_step
// in inkling2.c, over blocks of up to INK_T tokens, one command buffer per block.
// K/V cache in half: SWA slots keep a ring of n_swa + INK_T cells, full-attention slots one cell per position.
#include "metal_gpu.h"
#include "vit.h"
#include "inkling2_internal.h"
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define INK_T 512
#define NONE (~0u)
#define DS_SPLITS 256  // drafter attention: splits over the keys at most

typedef struct {   // a layer's small f32 weights: offsets in S
    uint32_t attn_norm, qkv_norm[3], q_clip, rel_clip, rel_bias, k_conv, v_conv, post_conv, ffn_post_conv;
    uint32_t attn_q, ffn_q, ffn_norm, probs_b, gus, ds, msg_q, abl;
} lso;

struct ink2_gpu {
    gpu g;   // device, queue, pipelines, weight chunks, S, act, I, xh; its Qwen4 fields stay unused
    lso so[MAX_PHYS]; uint32_t tok_norm, out_norm, out_q;
    id<MTLBuffer> cst, kc[MAX_SLOT], vc[MAX_SLOT];   // conv histories of every slot; K/V cache per slot
    uint32_t cells[MAX_SLOT], cst_slot;              // cache cells per slot; floats of conv history per slot
    // activations (floats in act), rows for INK_T tokens. X: 3 inputs (q, k, v) and msgs: 4 messages, INK_T rows apart
    uint32_t cur, prelude, bank_out, X, msgs, G[3], Z[3], GA[3], FG[3], q, k, v, r, sink, gt, dk, dv, att, a, F, lg, w, gu, h, eo, y, o,
             logits, part, blk[INK_MAXB], taps;   // o: [INK_T][E] (the final normed output), logits: [DS_BLK] rows
    // speculative verify: conv log (per slot [K-1 + DS_BLK] rows per stream, layout as cst), its start and length
    id<MTLBuffer> clog; uint32_t log_slot; int v_pos, v_n;
    vit *vit;   // the image encoder and the rows of the next image cells, NULL: none
    struct ink2_dspark *dsd;   // the drafter, NULL when none; its GPU state:
    struct {
        id<MTLBuffer> A, S, KV, I;
        uint32_t qn[3], kn[3], kcn[3], in_norm[3], post_norm[3], dflare[3], norm, mk_norm, ho_b, rnn_b;   // S
        uint32_t cx, ck, cv, fr, X, xn, q, k, v, att, a, g, u, hx, st, joint, c, mk, hb, z, logits, part;   // A
        uint32_t kc[3], vc[3], cells[3];   // KV, in halfs
    } ds;
};

// A: the activations the matmuls read and write (g->act, or the drafter's)
typedef struct { ink2 *m; struct ink2_gpu *ig; gpu *g; id<MTLCommandBuffer> cb; id<MTLComputeCommandEncoder> e; id<MTLBuffer> A; int T, pos0, par, first, verify; } pass;

static void bind(pass *b, int i, id<MTLBuffer> buf) { [b->e setBuffer:buf offset:0 atIndex:i]; }
#define ARGS(b, i, p) [(b)->e setBytes:&(p) length:sizeof(p) atIndex:(i)]
static void run3(pass *b, kpipe p, NSUInteger gx, NSUInteger gy, NSUInteger gz, NSUInteger threads) {
    if (!b->par || b->first) [b->e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    b->first = 0;
    [b->e setComputePipelineState:p];
    [b->e dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}
static void run(pass *b, kpipe p, NSUInteger groups, NSUInteger threads) { run3(b, p, groups, 1, 1, threads); }
static void grid(pass *b, kpipe p, NSUInteger n) { run(b, p, (n + 255) / 256, 256); }
// The dispatches between par_begin and par_end are independent: one barrier, before the first. Decode only: prefill
// matmuls pack their input into the one xh buffer.
static void par_begin(pass *b) { b->par = b->T <= MV_MAX_T; b->first = 1; }
static void par_end(pass *b) { b->par = 0; }

// METALMOE_PROF=1: split the command buffer at each stage boundary and sum GPU time per label (ink2_prof_dump)
static double prof_t[16]; static const char *prof_n[16]; static int prof_on = -1;
static void stage(pass *b, int id, const char *name) {
    if (prof_on < 0) prof_on = getenv("METALMOE_PROF") != NULL;
    if (!prof_on) return;
    [b->e endEncoding]; [b->cb commit]; [b->cb waitUntilCompleted];
    prof_n[id] = name; prof_t[id] += b->cb.GPUEndTime - b->cb.GPUStartTime;
    b->cb = [b->g->cq commandBuffer]; b->e = [b->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
}
void ink2_prof_dump(void) {
    for (int i = 0; i < 16; i++) if (prof_n[i]) fprintf(stderr, "  %-10s %8.1f ms\n", prof_n[i], prof_t[i] * 1e3);
    memset(prof_t, 0, sizeof prof_t);
}
// ---------------------------------------------------------------- matmuls (as in metalmoe_metal.m)
static void pack(pass *b, uint32_t n_in, uint32_t rows, uint32_t x, uint32_t xs, int list, uint32_t x_div) {
    gpu *g = b->g;
    PK p = { .n_in = n_in, .rows = rows, .x_off = x, .x_stride = xs, .use_list = list, .prow_off = g->i_prow, .x_div = x_div };
    bind(b, 0, g->act); bind(b, 1, g->I); ARGS(b, 2, p); bind(b, 3, g->xh);
    grid(b, g->pack_half, (NSUInteger)rows * n_in / 4);
}
// Y[T][ne1] = X[T][ne0] W^T, rows of X xs floats apart (0: ne0). f32: no half activations (router picks)
static void matmul(pass *b, const W *w, uint32_t x, uint32_t y, int T, uint32_t xs, int f32) {
    gpu *g = b->g;
    wchunk *c = chunk_of(g, w);
    int wt = wtype(w->type);
    uint32_t n_in = (uint32_t)w->ne0, no = (uint32_t)w->ne1;
    uint64_t off = (uint64_t)((const uint8_t *)w->d - c->base);
    if (!xs) xs = n_in;
    bool tensor = T > MV_MAX_T && g->tensor_mm && !f32 && b->A == g->act;   // pack reads g->act
    if (tensor) pack(b, n_in, T, x, xs, 0, 1);
    bind(b, 0, c->buf); bind(b, 1, b->A); bind(b, 2, g->I);
    if (T <= MV_MAX_T) {
        MV p = { .n_in = n_in, .n_out = no, .w_off = off, .x_off = x, .x_stride = xs, .y_off = y, .y_stride = no,
                 .lanes = mv_lanes(n_in), .n_tok = T, .x_div = 1 };
        ARGS(b, 3, p);
        run3(b, T <= 4 ? g->mv[wt] : g->mv8[wt], (no + 256 / p.lanes - 1) / (256 / p.lanes), 1, 1, 256);
        return;
    }
    MM p = { .n_in = n_in, .n_out = no, .w_off = off, .row_bytes = row_bytes(w->type, n_in), .x_off = x, .x_stride = xs,
             .y_off = y, .y_stride = no, .T = T, .x_div = 1 };
    ARGS(b, 3, p);
    if (tensor) { bind(b, 4, g->xh); run3(b, g->mh128[wt], (no + 63) / 64, (T + 127) / 128, 1, 128); }
    else run3(b, g->mm[wt], (no + 63) / 64, (T + 31) / 32, 1, 128);
}
// expert matmul over the T*K routed entries: entry v = token * K + k reads x row v / x_div, writes y row v
static void matmul_exp(pass *b, const W *w, uint32_t x, uint32_t y, uint32_t xs, uint32_t x_div) {
    gpu *g = b->g; int T = b->T, K = b->m->n_used;
    wchunk *c = chunk_of(g, w);
    int wt = wtype(w->type);
    uint32_t n_in = (uint32_t)w->ne0, no = (uint32_t)w->ne1;
    uint64_t rb = row_bytes(w->type, n_in), es = rb * no, off = (uint64_t)((const uint8_t *)w->d - c->base);
    if (T > MV_MAX_T && g->tensor_mm) pack(b, n_in, (uint32_t)T * K, x, xs, 1, x_div);
    bind(b, 0, c->buf); bind(b, 1, g->act); bind(b, 2, g->I);
    if (T <= MV_MAX_T) {
        MV p = { .n_in = n_in, .n_out = no, .w_off = off, .e_stride = es, .x_off = x, .x_stride = xs, .y_off = y,
                 .y_stride = no, .lanes = wt == WT_NVFP4 ? 16 : mv_lanes(n_in), .n_tok = 1, .x_div = x_div };   // nvfp4: 16 measured +20-30%
        ARGS(b, 3, p);
        run3(b, g->mv[wt], (no + 256 / p.lanes - 1) / (256 / p.lanes), (NSUInteger)T * K, 1, 256);
        return;
    }
    MM p = { .n_in = n_in, .n_out = no, .w_off = off, .e_stride = es, .row_bytes = rb, .x_off = x, .x_stride = xs,
             .y_off = y, .y_stride = no, .T = T, .use_list = 1, .list_off = g->i_list, .cnt_off = g->i_cnt,
             .list_stride = INK_T, .x_div = x_div, .offs_off = g->i_offs };
    ARGS(b, 3, p);
    if (g->tensor_mm) { bind(b, 4, g->xh); run3(b, g->mh64[wt], (no + 63) / 64, (T + 63) / 64, b->m->n_expert, 128); }
    else run3(b, g->mm[wt], (no + 63) / 64, (T + 31) / 32, b->m->n_expert, 128);
}

// ---------------------------------------------------------------- layer parts
static void rmsn(pass *b, uint32_t x, uint32_t xs, uint32_t y, uint32_t ys, uint32_t g_off, float eps, int T) {
    IRMS p = { .n = b->m->E, .x_off = x, .xs = xs, .y_off = y, .ys = ys, .g_off = g_off, .eps = eps };
    bind(b, 0, b->g->act); bind(b, 1, b->g->S); ARGS(b, 2, p);
    run(b, b->g->ink_rms, T, 256);
}
// nout outputs of mix(blocks, cur) with query rows q_off [nq][E] (output j >= nq: row nq - 1), output j at out + j*INK_T*E
static void mix(pass *b, const uint32_t *blk, int nb, uint32_t cur, uint32_t q_off, int nq, int nout, uint32_t out, int T) {
    IMIX p = { .T = T, .E = b->m->E, .nb = nb, .nq = nq, .cur_off = cur, .q_off = q_off, .out_off = out,
               .out_js = INK_T * b->m->E };
    memcpy(p.blk, blk, sizeof(uint32_t) * nb);
    bind(b, 0, b->g->act); bind(b, 1, b->g->S); ARGS(b, 2, p);
    run3(b, b->g->ink_mix, T, nout, 1, 256);
}
static void copy(pass *b, uint32_t dst, uint32_t src) {
    IRES p = { .T = b->T, .E = b->m->E, .cur_off = dst, .a_off = src };
    bind(b, 0, b->g->act); ARGS(b, 1, p);
    grid(b, b->g->ink_copy, (NSUInteger)b->T * b->m->E);
}
// stream at column X of slot s's history (k, v, attention output, FFN output: 0, KD, 2 KD, 2 KD + E); verify logs it
static void conv(pass *b, uint32_t x, uint32_t C, uint32_t heads, uint32_t dyn, uint32_t w_off, int s, uint32_t X) {
    struct ink2_gpu *ig = b->ig; uint32_t K = b->m->conv_k;
    ICONV p = { .T = b->T, .C = C, .K = K, .heads = heads, .x_off = x, .dyn_off = dyn, .w_off = w_off, .st_off = s * ig->cst_slot + (K - 1) * X,
                .log_off = b->verify ? s * ig->log_slot + (K - 1 + DS_BLK) * X : NONE };
    bind(b, 0, b->g->act); bind(b, 1, b->g->S); bind(b, 2, ig->cst); ARGS(b, 3, p); bind(b, 4, ig->clog);
    grid(b, b->g->ink_conv, C);
}
// x = x - tanh(forget) x + tanh(gain) msg, gated on [norm(x); norm(msg)]: controls c0 .. c0 + n - 1 (n <= 3) of
// x[i], msg[i], independent of each other, step by step (each its own scratch)
static void controls(pass *b, const ink2_layer *l, int c0, int n, const uint32_t *x, const uint32_t *msg) {
    struct ink2_gpu *ig = b->ig; uint32_t E = b->m->E; int T = b->T;
    par_begin(b);
    for (int i = 0; i < n; i++) { rmsn(b, x[i], E, ig->G[i], 2 * E, NONE, 1e-6f, T); rmsn(b, msg[i], E, ig->G[i] + E, 2 * E, NONE, 1e-6f, T); }
    par_begin(b);
    for (int i = 0; i < n; i++) matmul(b, &l->ctrl_down[c0 + i], ig->G[i], ig->Z[i], T, 0, 0);
    par_begin(b);
    for (int i = 0; i < n; i++) { matmul(b, &l->ctrl_gain[c0 + i], ig->Z[i], ig->GA[i], T, 0, 0); matmul(b, &l->ctrl_forget[c0 + i], ig->Z[i], ig->FG[i], T, 0, 0); }
    par_begin(b);
    for (int i = 0; i < n; i++) {
        ICTL p = { .T = T, .E = E, .x_off = x[i], .m_off = msg[i], .gain_off = ig->GA[i], .fg_off = ig->FG[i] };
        bind(b, 0, b->g->act); ARGS(b, 1, p);
        grid(b, b->g->ink_ctrl, (NSUInteger)T * E);
    }
    par_end(b);
}

// one layer visit, as layer_fwd in inkling2.c: physical layer il at depth ip, cache slot s; msgs: loop pass > 0
static void layer_enc(pass *b, int il, int ip, int s, uint32_t *blocks, int *nb, int *nstore, int msgs) {
    ink2 *m = b->m; struct ink2_gpu *ig = b->ig; gpu *g = b->g; const ink2_layer *l = &m->L[il]; const lso *so = &ig->so[il];
    int T = b->T;
    uint32_t E = m->E, TE = INK_T * E, KD = m->n_kv * m->D, H = m->n_head, KV = m->n_kv;
    int nx = l->swa && !msgs ? 1 : 3;   // SWA without messages: one input serves q, k and v
    uint32_t xj[3] = { ig->X, ig->X + (nx == 3) * TE, ig->X + (nx == 3) * 2 * TE };
    stage(b, 0, "pre");
    int mixed = l->attn_res_query.d != NULL;
    if (mixed) mix(b, blocks, *nb, ig->cur, so->attn_q, l->swa ? 1 : 3, nx, ig->X, T);
    uint32_t mj[3] = { ig->msgs, ig->msgs + TE, ig->msgs + 2 * TE };
    if (msgs) controls(b, l, 0, 3, xj, mj);
    par_begin(b);
    for (int j = 0; j < nx; j++) rmsn(b, mixed ? xj[j] : ig->cur, E, xj[j], E, l->swa ? so->attn_norm : so->qkv_norm[j], m->eps, T);

    par_end(b);
    stage(b, 1, "in mix/ctl");
    par_begin(b);
    matmul(b, &l->wq, xj[0], ig->q, T, 0, 0);
    matmul(b, &l->wk, xj[1], ig->k, T, 0, 0);
    matmul(b, &l->wv, xj[2], ig->v, T, 0, 0);
    matmul(b, &l->rel, xj[0], ig->r, T, 0, 0);
    matmul(b, &l->sink, xj[0], ig->sink, T, 0, 0);
    matmul(b, &l->gate, xj[0], ig->gt, T, 0, 0);
    if (!l->swa) { matmul(b, &l->k_conv_proj, xj[1], ig->dk, T, 0, 0); matmul(b, &l->v_conv_proj, xj[2], ig->dv, T, 0, 0); }
    par_end(b);
    stage(b, 2, "proj");
    par_begin(b);
    conv(b, ig->k, KD, KV, l->swa ? NONE : ig->dk, so->k_conv, s, 0);
    conv(b, ig->v, KD, KV, l->swa ? NONE : ig->dv, so->v_conv, s, KD);
    par_end(b);
    IATT ap = { .T = T, .pos0 = b->pos0, .H = H, .KV = KV, .D = m->D, .R = m->n_rel, .ext = l->swa ? m->n_swa : m->rel_extent,
                .n_swa = l->swa ? m->n_swa : 0, .cells = ig->cells[s], .q_off = ig->q, .k_off = ig->k, .v_off = ig->v,
                .r_off = ig->r, .sink_off = ig->sink, .gt_off = ig->gt, .att_off = ig->att, .qc_off = so->q_clip,
                .rc_off = so->rel_clip, .rb_off = so->rel_bias, .log_tau = !l->swa, .qk_clip = m->qk_clip,
                .rel_t = m->rel_clip_t, .alpha = m->log_alpha, .log_floor = m->log_floor, .eps = m->eps };
    stage(b, 3, "kvconv");
    bind(b, 0, g->act); bind(b, 1, g->S); bind(b, 2, ig->kc[s]); bind(b, 3, ig->vc[s]); ARGS(b, 4, ap);
    bind(b, 5, g->xh);   // q as half for ink_fa; free until the wo matmul packs its input
    run3(b, g->ink_qk, H + KV, T, 1, 32);
    if (T <= DS_BLK && H / KV <= 3) {   // decode, verify (G <= IDG): split over the keys, IDS_KEYS or more per split
        uint32_t pl = ap.pos0 + T - 1, p0 = ap.n_swa && pl + 1 > ap.n_swa ? pl + 1 - ap.n_swa : 0, range = pl + 1 - p0;   // the last token's
        uint32_t ns = (range + IDS_KEYS - 1) / IDS_KEYS;
        if (ns > IDS_MAX) ns = IDS_MAX;
        ap.chunk = (range + ns - 1) / ns; ap.nsplit = (range + ap.chunk - 1) / ap.chunk; ap.part_off = ig->part;
        ARGS(b, 4, ap);
        run3(b, g->ink_attn_dec, KV, ap.nsplit, T, 256);
        bind(b, 0, g->act); ARGS(b, 1, ap);
        run3(b, g->ink_attn_comb, H, T, 1, m->D);
    } else if (T > MV_MAX_T && g->tensor_mm) {
        uint32_t G = H / KV, QT = 32 / G;   // IFA_BQ rows per group
        run(b, g->ink_fa, KV * ((T + QT - 1) / QT), 128);
    } else
    run3(b, g->ink_attn, H, (T + 3) / 4, 1, T <= MV_MAX_T ? 1024 : 256);   // 4 tokens per group (IQB); decode: 32 simdgroups
    stage(b, 4, "attn");
    matmul(b, &l->wo, ig->att, ig->a, T, 0, 0);
    if (m->abl[il]) {   // METALMOE_ABLATE: a -= s B (Bᵀ a), the Qwen4 kernel
        HC hp = { .E = E, .T = T, .blk_off = ig->a, .abl_off = so->abl, .abl_k = m->abl_k, .abl_s = m->abl_s[il] };
        bind(b, 0, g->act); bind(b, 1, g->S); ARGS(b, 2, hp);
        run(b, g->ablate, T, 256);
    }
    conv(b, ig->a, E, 1, NONE, so->post_conv, s, 2 * KD);
    IRES rp = { .T = T, .E = E, .cur_off = ig->cur, .a_off = ig->a, .push = ip % m->block == 0 };
    if (rp.push) rp.blk_off = blocks[(*nb)++] = ig->blk[(*nstore)++];
    bind(b, 0, g->act); ARGS(b, 1, rp);
    run(b, g->ink_resid, T, 256);

    stage(b, 5, "wo/post");
    mix(b, blocks, *nb, ig->cur, so->ffn_q, 1, 1, ig->F, T);
    uint32_t fx = ig->F, fm = ig->msgs + 3 * TE;
    if (msgs) controls(b, l, 3, 1, &fx, &fm);
    rmsn(b, ig->F, E, ig->F, E, so->ffn_norm, m->eps, T);
    stage(b, 6, "ffn mix");
    matmul(b, &l->gate_inp, ig->F, ig->lg, T, 0, 1);
    IMOE mp = { .T = T, .NE = m->n_expert, .K = m->n_used, .E = E, .FF = m->n_ff, .lg_off = ig->lg, .ids_off = g->i_ids,
                .w_off = ig->w, .b_off = so->probs_b, .gus_off = so->gus, .ds_off = so->ds, .gu_off = ig->gu, .h_off = ig->h,
                .eo_off = ig->eo, .y_off = ig->y, .w_scale = m->w_scale, .beta = m->situ_b, .lbeta = m->situ_lb };
    bind(b, 0, g->act); bind(b, 1, g->I); bind(b, 2, g->S); ARGS(b, 3, mp);
    run(b, g->ink_router, T, 256);
    if (T > MV_MAX_T) {   // per-expert entry lists; packed-row order for mh
        MOE lp = { .NE = m->n_expert, .K = m->n_used, .T = T, .ids_off = g->i_ids, .list_off = g->i_list, .cnt_off = g->i_cnt,
                   .list_stride = INK_T };
        bind(b, 0, g->I); ARGS(b, 1, lp);
        run(b, g->moe_lists, m->n_expert, 1024);
        if (g->tensor_mm) { ARGS(b, 2, g->i_offs); ARGS(b, 3, g->i_prow); run(b, g->moe_offs, 1, m->n_expert); }
    }
    stage(b, 7, "router");
    matmul_exp(b, &l->gate_up, ig->F, ig->gu, E, m->n_used);
    bind(b, 0, g->act); bind(b, 1, g->I); bind(b, 2, g->S); ARGS(b, 3, mp);
    grid(b, g->ink_situ, (NSUInteger)T * m->n_used * m->n_ff);
    matmul_exp(b, &l->down, ig->h, ig->eo, m->n_ff, 1);
    bind(b, 0, g->act); bind(b, 1, g->I); bind(b, 2, g->S); ARGS(b, 3, mp);
    grid(b, g->ink_moe_sum, (NSUInteger)T * E);
    stage(b, 8, "experts");
    conv(b, ig->y, E, 1, NONE, so->ffn_post_conv, s, 2 * KD + E);
    IRES fp = { .T = T, .E = E, .cur_off = ig->cur, .a_off = ig->y };
    bind(b, 0, g->act); ARGS(b, 1, fp);
    run(b, g->ink_resid, T, 256);
    stage(b, 9, "post");
}

// the drafter's context of the block's positions, from the taps (pass b runs the target block)
static void ds_ctx(pass *b) {
    struct ink2_gpu *ig = b->ig; gpu *g = b->g; struct ink2_dspark *d = ig->dsd; int T = b->T;
    uint32_t E = d->E, TE = INK_T * E, KD = d->KV * d->D;
    DSMIX mp = { .T = T, .E = E, .pos0 = b->pos0, .tap_off = { ig->taps, ig->taps + TE, ig->taps + 2 * TE, ig->o },
                 .fr_off = ig->ds.fr, .fr_cells = INK_T, .g_off = { ig->ds.dflare[0], ig->ds.dflare[1], ig->ds.dflare[2], ig->ds.mk_norm } };
    for (int l = 0; l < 3; l++) mp.out_off[l] = ig->ds.cx + l * TE;
    memcpy(mp.mix, d->mix, sizeof mp.mix);
    bind(b, 0, g->act); bind(b, 1, ig->ds.A); bind(b, 2, ig->ds.S); ARGS(b, 3, mp);
    run3(b, g->ds_mix, T, 4, 1, 256);
    b->A = ig->ds.A;
    for (int l = 0; l < 3; l++) {
        matmul(b, &d->kc[l], ig->ds.cx + l * TE, ig->ds.ck + l * INK_T * KD, T, 0, 0);
        matmul(b, &d->vc[l], ig->ds.cx + l * TE, ig->ds.cv + l * INK_T * KD, T, 0, 0);
    }
    b->A = g->act;
    DSKV kp = { .T = T, .D = d->D, .KV = d->KV, .pos0 = b->pos0 };
    for (int l = 0; l < 3; l++) {
        kp.k_off[l] = ig->ds.ck + l * INK_T * KD; kp.v_off[l] = ig->ds.cv + l * INK_T * KD; kp.kn_off[l] = ig->ds.kcn[l];
        kp.kc_off[l] = ig->ds.kc[l]; kp.vc_off[l] = ig->ds.vc[l]; kp.cells[l] = ig->ds.cells[l];
    }
    bind(b, 0, ig->ds.A); bind(b, 1, ig->ds.S); bind(b, 2, ig->ds.KV); ARGS(b, 3, kp);
    run3(b, g->ds_kv, d->KV, T, 3, d->D);
}

// T tokens at position n_past, logits of the last into m->logits; verify: of every token, and the conv inputs logged
static int eval_block(ink2 *m, const int32_t *tok, int T, int verify) {
    struct ink2_gpu *ig = m->gpu; gpu *g = &ig->g;
    uint32_t E = m->E;
    float *A = g->act.contents;
    size_t erb = row_bytes(m->tok_embd.type, E);
    for (int t = 0; t < T; t++) dequant_row(m->tok_embd.type, (const uint8_t *)m->tok_embd.d + (size_t)tok[t] * erb, A + ig->cur + t * E, E);
    pass b = { .m = m, .ig = ig, .g = g, .A = g->act, .T = T, .pos0 = m->n_past, .verify = verify };
    b.cb = [g->cq commandBuffer]; b.e = [b.cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    // the embedding norm is of the tokens alone: over the runs of rows between the image cells
    int cells = vit_take(ig->vit, tok, T, A + ig->cur, E), pad = cells ? tok_find(m->tok, "<|unused_200054|>") : -1;
    for (int t = 0, u; t < T; t = u + 1) {
        for (u = t; u < T && !(tok[u] == pad && cells-- > 0); ) u++;
        if (u > t) rmsn(&b, ig->cur + t * E, E, ig->cur + t * E, E, ig->tok_norm, m->eps, u - t);
    }
    uint32_t blocks[INK_MAXB], bank[INK_MAXB];
    int nb = 0, nstore = 0, nbank = 0, S0 = m->loop_start, S1 = m->loop_end, visit = 0;
#define TAP() do { for (int k = 0; ig->dsd && k < 3; k++) if (m->tap_ids[k] == visit) copy(&b, ig->taps + k * INK_T * E, ig->cur); visit++; } while (0)
    for (int il = 0; il < S0; il++) { TAP(); layer_enc(&b, il, il, il, blocks, &nb, &nstore, 0); }
    int n_pre = nb;
    copy(&b, ig->prelude, ig->cur);
    for (int pass_i = 0; pass_i < m->n_pass; pass_i++) {
        if (pass_i > 0) {   // the bank: the previous pass's blocks after its first core block, and its output
            nbank = 0;
            for (int i = n_pre + 1; i < nb; i++) bank[nbank++] = blocks[i];
            nb = n_pre;
            copy(&b, ig->bank_out, ig->cur);
            copy(&b, ig->cur, ig->prelude);
        }
        for (int ip = S0; ip < S1; ip++) {
            int slot = pass_i == 0 ? ip : m->n_phys + (pass_i - 1) * (S1 - S0) + (ip - S0);
            if (pass_i > 0) mix(&b, bank, nbank, ig->bank_out, ig->so[ip].msg_q, 4, 4, ig->msgs, T);
            TAP();
            layer_enc(&b, ip, ip, slot, blocks, &nb, &nstore, pass_i > 0);
        }
    }
    for (int il = S1; il < m->n_phys; il++) { TAP(); layer_enc(&b, il, il, il, blocks, &nb, &nstore, 0); }
#undef TAP
    stage(&b, 0, "pre");
    // the head: only the block's last token, unless the drafter needs every final output or verify every logit row
    int all = ig->dsd || verify, n_o = all ? T : 1;
    uint32_t r0 = all ? 0 : (T - 1) * E, lb[INK_MAXB];
    for (int i = 0; i < nb; i++) lb[i] = blocks[i] + r0;
    mix(&b, lb, nb, ig->cur + r0, ig->out_q, 1, 1, ig->o, n_o);
    rmsn(&b, ig->o, E, ig->o, E, ig->out_norm, m->eps, n_o);
    matmul(&b, &m->output, verify ? ig->o : ig->o + (n_o - 1) * E, ig->logits, verify ? T : 1, 0, 0);
    stage(&b, 10, "head");
    if (ig->dsd) ds_ctx(&b);
    [b.e endEncoding]; [b.cb commit]; [b.cb waitUntilCompleted];
    if (b.cb.status == MTLCommandBufferStatusError) {
        fprintf(stderr, "inkling2 GPU: %s\n", b.cb.error.localizedDescription.UTF8String);
        return -1;
    }
    m->n_past += T;
    return 0;
}

float *ink2_eval_gpu(ink2 *m, const int32_t *tok, int n) {
    if (!m->gpu || n <= 0 || m->n_past + n > m->n_ctx) return NULL;
    for (int i = 0; i < n; i++) if (tok[i] < 0 || tok[i] >= m->n_vocab) return NULL;
    struct ink2_gpu *ig = m->gpu;
    if (m->n_past == 0) memset(ig->cst.contents, 0, ig->cst.length);   // a new sequence: empty conv histories
    for (int i = 0; i < n; i += INK_T)
        if (eval_block(m, tok + i, n - i < INK_T ? n - i : INK_T, 0)) return NULL;
    const float *lg = (const float *)ig->g.act.contents + ig->logits;
    for (int i = 0; i < m->n_vocab; i++) m->logits[i] = m->softcap > 0 ? m->softcap * tanhf(lg[i] / m->softcap) : lg[i];
    return m->logits;
}

// ---------------------------------------------------------------- setup
static uint32_t region(size_t *top, size_t n) {
    uint32_t o = (uint32_t)*top;
    *top += (n + 63) & ~(size_t)63;
    return o;
}
static size_t nel(const W *w) { return (size_t)w->ne0 * w->ne1 * w->ne2; }

static void load_small(struct ink2_gpu *ig, ink2 *m) {
    gpu *g = &ig->g; size_t top = 0, E = m->E;
    // two rounds: offsets, then the values (dequantized to f32)
    for (int fill = 0; fill < 2; fill++) {
        float *S = fill ? g->S.contents : NULL;
#define PUT(off, w) do { if (!fill) (off) = region(&top, nel(&(w))); else dequant_row((w).type, (w).d, S + (off), nel(&(w))); } while (0)
#define PUT_OPT(off, w) do { if ((w).d) PUT(off, w); else (off) = NONE; } while (0)
        for (int il = 0; il < m->n_phys; il++) {
            const ink2_layer *l = &m->L[il]; lso *so = &ig->so[il];
            if (l->swa) PUT(so->attn_norm, l->attn_norm);
            else { PUT(so->qkv_norm[0], l->q_norm); PUT(so->qkv_norm[1], l->k_norm); PUT(so->qkv_norm[2], l->v_norm); }
            PUT(so->q_clip, l->q_clip); PUT(so->rel_clip, l->rel_clip); PUT(so->rel_bias, l->rel_bias);
            PUT(so->k_conv, l->k_conv); PUT(so->v_conv, l->v_conv); PUT(so->post_conv, l->post_conv); PUT(so->ffn_post_conv, l->ffn_post_conv);
            PUT_OPT(so->attn_q, l->attn_res_query); PUT(so->ffn_q, l->ffn_res_query); PUT(so->ffn_norm, l->ffn_norm);
            PUT_OPT(so->probs_b, l->probs_b); PUT_OPT(so->gus, l->gate_up_s); PUT_OPT(so->ds, l->down_s); PUT_OPT(so->msg_q, l->msg_query);
            if (m->abl[il]) {
                if (!fill) so->abl = region(&top, E * m->abl_k);
                else memcpy(S + so->abl, m->abl[il], sizeof(float) * E * m->abl_k);
            }
        }
        PUT(ig->tok_norm, m->tok_norm); PUT(ig->out_norm, m->output_norm); PUT(ig->out_q, m->output_res_query);
#undef PUT
#undef PUT_OPT
        if (!fill) g->S = [g->dev newBufferWithLength:top * 4 options:MTLResourceStorageModeShared];
    }
}

static void alloc_scratch(struct ink2_gpu *ig, ink2 *m) {
    gpu *g = &ig->g;
    size_t Tm = INK_T, E = m->E, QD = (size_t)m->n_head * m->D, KD = (size_t)m->n_kv * m->D, K = m->n_used, top = 0;
    ig->cur = region(&top, Tm * E); ig->prelude = region(&top, Tm * E); ig->bank_out = region(&top, Tm * E);
    ig->X = region(&top, 3 * Tm * E); ig->msgs = region(&top, 4 * Tm * E);
    for (int i = 0; i < 3; i++) {   // one per control run side by side
        ig->G[i] = region(&top, Tm * 2 * E); ig->Z[i] = region(&top, Tm * m->rank); ig->GA[i] = region(&top, Tm * E); ig->FG[i] = region(&top, Tm * E);
    }
    ig->q = region(&top, Tm * QD); ig->k = region(&top, Tm * KD); ig->v = region(&top, Tm * KD);
    ig->r = region(&top, Tm * m->n_rel * m->n_head); ig->sink = region(&top, Tm * m->n_head); ig->gt = region(&top, Tm * QD);
    ig->dk = region(&top, Tm * m->conv_k * m->n_kv); ig->dv = region(&top, Tm * m->conv_k * m->n_kv);
    ig->att = region(&top, Tm * QD); ig->a = region(&top, Tm * E); ig->F = region(&top, Tm * E);
    ig->lg = region(&top, Tm * m->n_expert); ig->w = region(&top, Tm * K);
    ig->gu = region(&top, Tm * K * 2 * m->n_ff); ig->h = region(&top, Tm * K * m->n_ff); ig->eo = region(&top, Tm * K * E);
    ig->y = region(&top, Tm * E); ig->o = region(&top, Tm * E); ig->logits = region(&top, (size_t)DS_BLK * m->n_vocab_pad);
    ig->taps = region(&top, 3 * Tm * E);
    ig->part = region(&top, (size_t)DS_BLK * m->n_head * IDS_MAX * (m->D + 2));
    for (int i = 0; i < INK_MAXB; i++) ig->blk[i] = region(&top, Tm * E);
    g->act = [g->dev newBufferWithLength:top * 4 options:MTLResourceStorageModeShared];
    size_t ti = 0, NE = m->n_expert;
    g->i_ids = region(&ti, Tm * K); g->i_list = region(&ti, NE * Tm); g->i_cnt = region(&ti, NE); g->i_offs = region(&ti, NE);
    g->i_prow = region(&ti, Tm * K);
    g->I = [g->dev newBufferWithLength:ti * 4 options:MTLResourceStorageModeShared];
    size_t xin = E > (size_t)m->n_ff ? E : m->n_ff, dense = 2 * E > QD ? 2 * E : QD;
    g->xh = [g->dev newBufferWithLength:2 * (Tm * K * xin > Tm * dense ? Tm * K * xin : Tm * dense) options:MTLResourceStorageModePrivate];
    if (!g->act || !g->I || !g->xh) { fprintf(stderr, "inkling2 GPU: scratch allocation failed\n"); exit(1); }
}

// bytes of one K/V cache cell: per kv head D int8 + D / 32 half scales (IKR in the kernels)
static size_t kv_row(ink2 *m) { return (size_t)m->n_kv * (m->D + m->D / 16); }

static void alloc_state(struct ink2_gpu *ig, ink2 *m) {
    gpu *g = &ig->g;
    size_t KD = (size_t)m->n_kv * m->D;
    ig->cst_slot = (m->conv_k - 1) * (2 * KD + 2 * m->E);
    ig->cst = [g->dev newBufferWithLength:sizeof(float) * ig->cst_slot * m->n_slot options:MTLResourceStorageModeShared];
    ig->log_slot = (m->conv_k - 1 + DS_BLK) * (2 * KD + 2 * m->E);
    ig->clog = [g->dev newBufferWithLength:sizeof(float) * ig->log_slot * m->n_slot options:MTLResourceStorageModeShared];
    for (int s = 0; s < m->n_slot; s++) {
        int il = s < m->n_phys ? s : m->loop_start + (s - m->n_phys) % (m->loop_end - m->loop_start);
        ig->cells[s] = m->L[il].swa && m->n_swa + INK_T < m->n_ctx ? m->n_swa + INK_T : m->n_ctx;
        // shared: snapshots copy rows with memcpy
        ig->kc[s] = [g->dev newBufferWithLength:kv_row(m) * ig->cells[s] options:MTLResourceStorageModeShared];
        ig->vc[s] = [g->dev newBufferWithLength:kv_row(m) * ig->cells[s] options:MTLResourceStorageModeShared];
        if (!ig->kc[s] || !ig->vc[s]) { fprintf(stderr, "inkling2 GPU: K/V cache allocation failed (n_ctx %d)\n", m->n_ctx); exit(1); }
    }
}

int ink2_gpu_init(ink2 *m, const char *mmproj) {
    int pushes = 0;   // residual streams stored per token: one per block start, loop passes included
    for (int ip = 0; ip < m->n_phys; ip++) pushes += ip % m->block == 0;
    for (int ip = m->loop_start; ip < m->loop_end; ip++) pushes += (m->n_pass - 1) * (ip % m->block == 0);
    if (m->D != 128 || m->n_rel > 16 || (m->n_swa + INK_T) % 64 || m->n_head / m->n_kv > 32 || m->n_expert > 256 || m->conv_k > 8 || m->E % 4 || pushes > INK_MAXB) {
        fprintf(stderr, "inkling2 GPU: unsupported sizes (head dim, relative dims, experts, conv width or depth)\n");
        return -1;
    }
    struct ink2_gpu *ig = calloc(1, sizeof *ig);
    if (!ig) return -1;
    gpu *g = &ig->g;
    g->dev = MTLCreateSystemDefaultDevice();
    if (!g->dev) return -1;
    g->cq = [g->dev newCommandQueue];
    if (load_pipelines(g)) return -1;
    const gtensor **ts = malloc(m->g.n_tensors * sizeof *ts);
    for (uint64_t i = 0; i < m->g.n_tensors; i++) ts[i] = &m->g.t[i];
    map_tensors(g, &m->g, ts, (int)m->g.n_tensors);
    free(ts);
    load_small(ig, m);
    alloc_scratch(ig, m);
    alloc_state(ig, m);
    m->gpu = ig;
    return mmproj && !(ig->vit = vit_load(g, mmproj, VIT_INKLING2, m->tok, m->E)) ? -1 : 0;
}
vit *ink2_vit(const ink2 *m) { return m->gpu ? m->gpu->vit : NULL; }

// ---------------------------------------------------------------- snapshots (server prompt cache)
// The state after n positions: the conv histories, the K/V rows of the last n_swa positions of the ring slots (later
// positions overwrite them), and with kv the rows [0, n) of the full-attention slots too. Without kv a restore relies
// on those rows being untouched since: only positions >= n were written (rewinding the same conversation).
struct ink2_snap { int n, kv; size_t len; uint8_t *d; };
enum { SNAP_MAGIC = 0x32534b49 };   // "IKS2"

// rows [*p0, n) of slot s that a snapshot holds
static int snap_rows(ink2 *m, int s, int n, int kv, int *p0) {
    struct ink2_gpu *ig = m->gpu;
    int ring = ig->cells[s] < (uint32_t)m->n_ctx;
    *p0 = ring && n > m->n_swa ? n - m->n_swa : 0;
    return ring || kv ? n - *p0 : 0;
}
static size_t snap_len(ink2 *m, int n, int kv) {
    struct ink2_gpu *ig = m->gpu;
    size_t len = ig->cst.length, rb = kv_row(m);
    for (int s = 0; s < m->n_slot; s++) { int p0; len += 2 * rb * snap_rows(m, s, n, kv, &p0); }
    return len;
}
// save: state -> d; else d -> state
static void snap_copy(ink2 *m, uint8_t *d, int n, int kv, int save) {
    struct ink2_gpu *ig = m->gpu;
    size_t rb = kv_row(m);
    if (save) memcpy(d, ig->cst.contents, ig->cst.length); else memcpy(ig->cst.contents, d, ig->cst.length);
    d += ig->cst.length;
    for (int s = 0; s < m->n_slot; s++) {
        int p0, k = snap_rows(m, s, n, kv, &p0);
        for (int c = 0; c < 2; c++) {
            uint8_t *buf = (c ? ig->vc[s] : ig->kc[s]).contents;
            for (int p = p0; p < p0 + k; p++, d += rb) {
                uint8_t *row = buf + (size_t)(p % ig->cells[s]) * rb;
                if (save) memcpy(d, row, rb); else memcpy(row, d, rb);
            }
        }
    }
}
ink2_snap *ink2_gpu_snap(ink2 *m, int kv) {
    if (!m->gpu || !m->n_past) return NULL;
    ink2_snap *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->n = m->n_past; s->kv = kv; s->len = snap_len(m, s->n, kv);
    if (!(s->d = malloc(s->len))) { free(s); return NULL; }
    snap_copy(m, s->d, s->n, kv, 1);
    return s;
}
int ink2_gpu_restore(ink2 *m, const ink2_snap *s) {
    if (!m->gpu || !s || s->n > m->n_ctx || s->len != snap_len(m, s->n, s->kv)) return -1;
    snap_copy(m, s->d, s->n, s->kv, 0);
    m->n_past = s->n;
    return 0;
}
void ink2_snap_free(ink2_snap *s) { if (s) { free(s->d); free(s); } }
int ink2_snap_n(const ink2_snap *s) { return s->n; }
int ink2_snap_write(const ink2_snap *s, FILE *f) {
    uint32_t h[3] = { SNAP_MAGIC, (uint32_t)s->n, (uint32_t)s->kv };
    uint64_t len = s->len;
    return fwrite(h, sizeof h, 1, f) == 1 && fwrite(&len, 8, 1, f) == 1 && fwrite(s->d, 1, s->len, f) == s->len ? 0 : -1;
}
ink2_snap *ink2_snap_read(ink2 *m, FILE *f) {
    uint32_t h[3]; uint64_t len;
    if (!m->gpu || fread(h, sizeof h, 1, f) != 1 || fread(&len, 8, 1, f) != 1 || h[0] != SNAP_MAGIC || h[2] > 1 ||
        (int)h[1] <= 0 || (int)h[1] > m->n_ctx || len != snap_len(m, h[1], h[2])) return NULL;
    ink2_snap *s = calloc(1, sizeof *s);
    if (!s || !(s->d = malloc(len)) || fread(s->d, 1, len, f) != len) { if (s) free(s->d); free(s); return NULL; }
    s->n = h[1]; s->kv = h[2]; s->len = len;
    return s;
}

// ---------------------------------------------------------------- speculative decoding (DSpark drafter)
float *ink2_verify_gpu(ink2 *m, const int32_t *tok, int n) {
    if (!m->gpu || n <= 0 || n > DS_BLK || m->n_past + n > m->n_ctx) return NULL;
    for (int i = 0; i < n; i++) if (tok[i] < 0 || tok[i] >= m->n_vocab) return NULL;
    struct ink2_gpu *ig = m->gpu;
    if (m->n_past == 0) memset(ig->cst.contents, 0, ig->cst.length);
    ig->v_pos = m->n_past; ig->v_n = n;
    if (eval_block(m, tok, n, 1)) return NULL;
    return (float *)ig->g.act.contents + ig->logits;
}
// conv histories after the first keep tokens of the verify: rows keep .. keep + K - 2 of each logged stream. The K/V
// rows past them are rewritten before any later token reads them (the SWA ring has INK_T spare cells).
void ink2_gpu_keep(ink2 *m, int n_past) {
    struct ink2_gpu *ig = m->gpu;
    int keep = n_past - ig->v_pos, K = m->conv_k;
    if (keep < 0 || keep > ig->v_n) return;
    m->n_past = n_past;
    if (keep == ig->v_n) return;
    uint32_t KD = m->n_kv * m->D, X[4] = { 0, KD, 2 * KD, 2 * KD + m->E }, C[4] = { KD, KD, m->E, m->E };
    float *st = ig->cst.contents, *lg = ig->clog.contents;
    for (int s = 0; s < m->n_slot; s++)
        for (int j = 0; j < 4; j++)
            memcpy(st + s * ig->cst_slot + (K - 1) * X[j], lg + s * ig->log_slot + (K - 1 + DS_BLK) * X[j] + (size_t)keep * C[j],
                   sizeof(float) * (K - 1) * C[j]);
}

int ink2_dspark_gpu_init(struct ink2_dspark *d) {
    ink2 *m = d->m; struct ink2_gpu *ig = m->gpu; gpu *g = &ig->g;
    if (d->D != 128 || d->H / d->KV * DS_BLK != 24) { fprintf(stderr, "dspark GPU: unsupported sizes\n"); return -1; }
    size_t page = getpagesize(), len = (d->map_n + page - 1) & ~(page - 1);
    wchunk *c = &g->ch[g->nch++];
    c->base = d->map; c->len = len;
    c->buf = [g->dev newBufferWithBytesNoCopy:(void *)d->map length:len options:MTLResourceStorageModeShared deallocator:nil];
    if (!c->buf) { fprintf(stderr, "dspark GPU: no-copy buffer failed\n"); return -1; }
    size_t E = d->E, top = 0, R = DS_BLK, QD = (size_t)d->H * d->D, KD = (size_t)d->KV * d->D, Tm = INK_T;
    // small weights
    float **v[] = { &d->qn[0], &d->qn[1], &d->qn[2], &d->kn[0], &d->kn[1], &d->kn[2], &d->kcn[0], &d->kcn[1], &d->kcn[2],
                    &d->in_norm[0], &d->in_norm[1], &d->in_norm[2], &d->post_norm[0], &d->post_norm[1], &d->post_norm[2],
                    &d->dflare[0], &d->dflare[1], &d->dflare[2], &d->norm, &d->mk_norm, &d->ho_b, &d->rnn_b };
    uint32_t *o[] = { &ig->ds.qn[0], &ig->ds.qn[1], &ig->ds.qn[2], &ig->ds.kn[0], &ig->ds.kn[1], &ig->ds.kn[2],
                      &ig->ds.kcn[0], &ig->ds.kcn[1], &ig->ds.kcn[2], &ig->ds.in_norm[0], &ig->ds.in_norm[1], &ig->ds.in_norm[2],
                      &ig->ds.post_norm[0], &ig->ds.post_norm[1], &ig->ds.post_norm[2], &ig->ds.dflare[0], &ig->ds.dflare[1],
                      &ig->ds.dflare[2], &ig->ds.norm, &ig->ds.mk_norm, &ig->ds.ho_b, &ig->ds.rnn_b };
    size_t n[] = { 128, 128, 128, 128, 128, 128, 128, 128, 128, E, E, E, E, E, E, E, E, E, E, E, E, 3 * DS_RANK };
    for (int i = 0; i < 22; i++) *o[i] = region(&top, n[i]);
    ig->ds.S = [g->dev newBufferWithLength:top * 4 options:MTLResourceStorageModeShared];
    for (int i = 0; i < 22; i++) memcpy((float *)ig->ds.S.contents + *o[i], *v[i], n[i] * 4);
    // scratch
    top = 0;
    ig->ds.cx = region(&top, 3 * Tm * E); ig->ds.ck = region(&top, 3 * Tm * KD); ig->ds.cv = region(&top, 3 * Tm * KD);
    ig->ds.fr = region(&top, Tm * E);
    ig->ds.X = region(&top, R * E); ig->ds.xn = region(&top, R * E); ig->ds.q = region(&top, R * QD);
    ig->ds.k = region(&top, R * KD); ig->ds.v = region(&top, R * KD); ig->ds.att = region(&top, R * QD);
    ig->ds.a = region(&top, R * E); ig->ds.g = region(&top, R * d->FF); ig->ds.u = region(&top, R * d->FF);
    ig->ds.hx = region(&top, R * E); ig->ds.st = region(&top, DS_RANK); ig->ds.joint = region(&top, 2 * DS_RANK + 2 * E);
    ig->ds.c = region(&top, 3 * DS_RANK); ig->ds.mk = region(&top, DS_RANK); ig->ds.hb = region(&top, E); ig->ds.z = region(&top, E);
    ig->ds.logits = region(&top, m->n_vocab_pad); ig->ds.part = region(&top, KD / d->D * DS_SPLITS * 24 * (d->D + 4));
    ig->ds.A = [g->dev newBufferWithLength:top * 4 options:MTLResourceStorageModeShared];
    ig->ds.I = [g->dev newBufferWithLength:4 * (DS_BLK + 1) options:MTLResourceStorageModeShared];
    // context K/V: layers 0 and 2 a ring over their window (and a block of spare cells), layer 1 every position
    size_t kvn = 0;
    for (int l = 0; l < 3; l++) {
        ig->ds.cells[l] = l != 1 && DS_WIN + INK_T < m->n_ctx ? DS_WIN + INK_T : m->n_ctx;
        ig->ds.kc[l] = (uint32_t)kvn; kvn += ig->ds.cells[l] * KD;
        ig->ds.vc[l] = (uint32_t)kvn; kvn += ig->ds.cells[l] * KD;
    }
    ig->ds.KV = [g->dev newBufferWithLength:kvn * 2 options:MTLResourceStorageModePrivate];
    if (!ig->ds.S || !ig->ds.A || !ig->ds.I || !ig->ds.KV) { fprintf(stderr, "dspark GPU: allocation failed\n"); return -1; }
    ig->dsd = d;
    return 0;
}

// y rows = norm(x rows) * S[g_off] on the drafter's buffers
static void ds_rms(pass *b, uint32_t x, uint32_t y, uint32_t g_off, int T) {
    IRMS p = { .n = b->m->E, .x_off = x, .xs = b->m->E, .y_off = y, .ys = b->m->E, .g_off = g_off, .eps = 1e-6f };
    bind(b, 0, b->ig->ds.A); bind(b, 1, b->ig->ds.S); ARGS(b, 2, p);
    run(b, b->g->ink_rms, T, 256);
}
static void ds_add(pass *b, uint32_t x, uint32_t a, int T) {
    IRES p = { .T = T, .E = b->m->E, .cur_off = x, .a_off = a };
    bind(b, 0, b->ig->ds.A); ARGS(b, 1, p);
    run(b, b->g->ink_resid, T, 256);
}

int ink2_dspark_gpu_draft(struct ink2_dspark *d, int32_t anchor, int pos, int n, int32_t *out) {
    ink2 *m = d->m; struct ink2_gpu *ig = m->gpu; gpu *g = &ig->g;
    int E = d->E, H = d->H, KV = d->KV, D = d->D, R = DS_BLK;
    float *A = ig->ds.A.contents;
    int32_t *I = ig->ds.I.contents;
    // the block: norm(embed(anchor)) * token_embd_norm, then the mask; a zero Markov state
    dequant_row(m->tok_embd.type, (const uint8_t *)m->tok_embd.d + (size_t)anchor * row_bytes(m->tok_embd.type, E), A + ig->ds.X, E);
    double ss = 0;
    for (int i = 0; i < E; i++) ss += (double)A[ig->ds.X + i] * A[ig->ds.X + i];
    float k = 1.0f / sqrtf((float)(ss / E) + 1e-6f);
    for (int i = 0; i < E; i++) A[ig->ds.X + i] *= k * d->tok_norm[i];
    for (int r = 1; r < R; r++) memcpy(A + ig->ds.X + r * E, d->mask, sizeof(float) * E);
    memset(A + ig->ds.st, 0, sizeof(float) * DS_RANK);
    I[0] = anchor;
    pass b = { .m = m, .ig = ig, .g = g, .A = ig->ds.A, .T = R, .pos0 = pos };
    b.cb = [g->cq commandBuffer]; b.e = [b.cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    for (int l = 0; l < 3; l++) {
        ds_rms(&b, ig->ds.X, ig->ds.xn, ig->ds.in_norm[l], R);
        matmul(&b, &d->q[l], ig->ds.xn, ig->ds.q, R, 0, 0);
        matmul(&b, &d->k[l], ig->ds.xn, ig->ds.k, R, 0, 0);
        matmul(&b, &d->v[l], ig->ds.xn, ig->ds.v, R, 0, 0);
        DSQK qp = { .H = H, .KV = KV, .D = D, .pos0 = pos, .q_off = ig->ds.q, .k_off = ig->ds.k, .qn_off = ig->ds.qn[l], .kn_off = ig->ds.kn[l] };
        bind(&b, 0, ig->ds.A); bind(&b, 1, ig->ds.S); ARGS(&b, 2, qp);
        run3(&b, g->ds_qk, H + KV, R, 1, D);
        uint32_t lo = l != 1 && pos > DS_WIN ? pos - DS_WIN : 0, nk = pos - lo + R, ns = (nk + 63) / 64;
        if (ns > DS_SPLITS) ns = DS_SPLITS;
        DSATT ap = { .H = H, .KV = KV, .D = D, .R = R, .nc = pos - lo, .lo = lo, .cells = ig->ds.cells[l], .kc_off = ig->ds.kc[l],
                     .vc_off = ig->ds.vc[l], .q_off = ig->ds.q, .k_off = ig->ds.k, .v_off = ig->ds.v, .part_off = ig->ds.part,
                     .chunk = (nk + ns - 1) / ns, .att_off = ig->ds.att };
        ap.nsplit = (nk + ap.chunk - 1) / ap.chunk;
        bind(&b, 0, ig->ds.A); bind(&b, 1, ig->ds.KV); ARGS(&b, 2, ap);
        run3(&b, g->ds_attn, KV, ap.nsplit, 1, 32);
        bind(&b, 0, ig->ds.A); ARGS(&b, 1, ap);
        run3(&b, g->ds_comb, H, R, 1, D);
        matmul(&b, &d->o[l], ig->ds.att, ig->ds.a, R, 0, 0);
        ds_add(&b, ig->ds.X, ig->ds.a, R);
        ds_rms(&b, ig->ds.X, ig->ds.xn, ig->ds.post_norm[l], R);
        matmul(&b, &d->gate[l], ig->ds.xn, ig->ds.g, R, 0, 0);
        matmul(&b, &d->up[l], ig->ds.xn, ig->ds.u, R, 0, 0);
        IRES sp = { .T = R, .E = d->FF, .cur_off = ig->ds.g, .a_off = ig->ds.u };
        bind(&b, 0, ig->ds.A); ARGS(&b, 1, sp);
        grid(&b, g->ds_silu, (NSUInteger)R * d->FF);
        matmul(&b, &d->down[l], ig->ds.g, ig->ds.a, R, 0, 0);
        ds_add(&b, ig->ds.X, ig->ds.a, R);
    }
    ds_rms(&b, ig->ds.X, ig->ds.hx, ig->ds.norm, R);
    // the Markov head, row by row: each step's argmax is the next step's previous token
    wchunk *wc = chunk_of(g, &d->w1);
    for (int r = 1; r <= n; r++) {
        DSMK kp = { .E = E, .R = DS_RANK, .r = r, .st_off = ig->ds.st, .joint_off = ig->ds.joint, .hx_off = ig->ds.hx,
                    .fr_off = ig->ds.fr + ((pos - 1) % INK_T) * E, .c_off = ig->ds.c, .b_off = ig->ds.rnn_b, .mk_off = ig->ds.mk,
                    .z_off = ig->ds.z, .hb_off = ig->ds.hb, .hob_off = ig->ds.ho_b,
                    .w1_off = (uint64_t)((const uint8_t *)d->w1.d - wc->base) / 2 };
        bind(&b, 0, ig->ds.A); bind(&b, 1, ig->ds.I); bind(&b, 2, wc->buf); ARGS(&b, 3, kp);
        run(&b, g->ds_joint, 1, 256);
        matmul(&b, &d->rnn, ig->ds.joint, ig->ds.c, 1, 0, 0);
        bind(&b, 0, ig->ds.A); bind(&b, 1, ig->ds.S); ARGS(&b, 2, kp);
        run(&b, g->ds_gru, 1, 256);
        matmul(&b, &d->ho, ig->ds.mk, ig->ds.hb, 1, 0, 0);
        bind(&b, 0, ig->ds.A); bind(&b, 1, ig->ds.S); ARGS(&b, 2, kp);
        grid(&b, g->ds_z, E);
        matmul(&b, &m->output, ig->ds.z, ig->ds.logits, 1, 0, 0);
        AMX xp = { .x_off = ig->ds.logits, .n = m->n_vocab, .out_off = r };
        bind(&b, 0, ig->ds.A); bind(&b, 1, ig->ds.I); ARGS(&b, 2, xp);
        run(&b, g->argmax_row, 1, 1024);
    }
    [b.e endEncoding]; [b.cb commit]; [b.cb waitUntilCompleted];
    if (b.cb.status == MTLCommandBufferStatusError) { fprintf(stderr, "dspark GPU: %s\n", b.cb.error.localizedDescription.UTF8String); return 0; }
    memcpy(out, I + 1, sizeof(int32_t) * n);
    return n;
}
