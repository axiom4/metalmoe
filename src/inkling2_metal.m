// Metal forward pass for Inkling 2 (inkling2_loop). Host side: the Inkling kernels are in src/kernels/inkling2.metal,
// the matmuls (matmul.metal) and expert lists (moe.metal) are shared with Qwen4. Same order of operations as ink2_step
// in inkling2.c, over blocks of up to INK_T tokens, one command buffer per block.
// K/V cache in half: SWA slots keep a ring of n_swa + INK_T cells, full-attention slots one cell per position.
#include "metal_gpu.h"
#include "inkling2_internal.h"
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define INK_T 512
#define NONE (~0u)
#define IDS_KEYS 256   // decode attention: keys per split at least
#define IDS_MAX 64     // and at most this many splits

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
             logits, part, blk[INK_MAXB];
};

typedef struct { ink2 *m; struct ink2_gpu *ig; gpu *g; id<MTLCommandBuffer> cb; id<MTLComputeCommandEncoder> e; int T, pos0, par, first; } pass;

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
    bool tensor = T > MV_MAX_T && g->tensor_mm && !f32;
    if (tensor) pack(b, n_in, T, x, xs, 0, 1);
    bind(b, 0, c->buf); bind(b, 1, g->act); bind(b, 2, g->I);
    if (T <= MV_MAX_T) {
        MV p = { .n_in = n_in, .n_out = no, .w_off = off, .x_off = x, .x_stride = xs, .y_off = y, .y_stride = no,
                 .lanes = mv_lanes(n_in), .n_tok = T, .x_div = 1 };
        ARGS(b, 3, p);
        run3(b, g->mv[wt], (no + 256 / p.lanes - 1) / (256 / p.lanes), 1, 1, 256);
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
static void conv(pass *b, uint32_t x, uint32_t C, uint32_t heads, uint32_t dyn, uint32_t w_off, uint32_t st_off) {
    ICONV p = { .T = b->T, .C = C, .K = b->m->conv_k, .heads = heads, .x_off = x, .dyn_off = dyn, .w_off = w_off, .st_off = st_off };
    bind(b, 0, b->g->act); bind(b, 1, b->g->S); bind(b, 2, b->ig->cst); ARGS(b, 3, p);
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
    int T = b->T, K = m->conv_k;
    uint32_t E = m->E, TE = INK_T * E, KD = m->n_kv * m->D, H = m->n_head, KV = m->n_kv;
    int nx = l->swa && !msgs ? 1 : 3;   // SWA without messages: one input serves q, k and v
    uint32_t xj[3] = { ig->X, ig->X + (nx == 3) * TE, ig->X + (nx == 3) * 2 * TE }, st = s * ig->cst_slot;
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
    conv(b, ig->k, KD, KV, l->swa ? NONE : ig->dk, so->k_conv, st);
    conv(b, ig->v, KD, KV, l->swa ? NONE : ig->dv, so->v_conv, st + (K - 1) * KD);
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
    if (T == 1 && H / KV <= 3) {   // decode (G <= IDG): split over the keys, IDS_KEYS or more per split
        uint32_t p0 = ap.n_swa && ap.pos0 + 1 > ap.n_swa ? ap.pos0 + 1 - ap.n_swa : 0, range = ap.pos0 + 1 - p0;
        uint32_t ns = (range + IDS_KEYS - 1) / IDS_KEYS;
        if (ns > IDS_MAX) ns = IDS_MAX;
        ap.chunk = (range + ns - 1) / ns; ap.nsplit = (range + ap.chunk - 1) / ap.chunk; ap.part_off = ig->part;
        ARGS(b, 4, ap);
        run3(b, g->ink_attn_dec, KV, ap.nsplit, 1, 256);
        bind(b, 0, g->act); ARGS(b, 1, ap);
        run(b, g->ink_attn_comb, H, m->D);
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
    conv(b, ig->a, E, 1, NONE, so->post_conv, st + (K - 1) * 2 * KD);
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
    conv(b, ig->y, E, 1, NONE, so->ffn_post_conv, st + (K - 1) * (2 * KD + E));
    IRES fp = { .T = T, .E = E, .cur_off = ig->cur, .a_off = ig->y };
    bind(b, 0, g->act); ARGS(b, 1, fp);
    run(b, g->ink_resid, T, 256);
    stage(b, 9, "post");
}

// T tokens at position n_past, logits of the last into m->logits
static int eval_block(ink2 *m, const int32_t *tok, int T) {
    struct ink2_gpu *ig = m->gpu; gpu *g = &ig->g;
    uint32_t E = m->E;
    float *A = g->act.contents;
    size_t erb = row_bytes(m->tok_embd.type, E);
    for (int t = 0; t < T; t++) dequant_row(m->tok_embd.type, (const uint8_t *)m->tok_embd.d + (size_t)tok[t] * erb, A + ig->cur + t * E, E);
    pass b = { .m = m, .ig = ig, .g = g, .T = T, .pos0 = m->n_past };
    b.cb = [g->cq commandBuffer]; b.e = [b.cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    rmsn(&b, ig->cur, E, ig->cur, E, ig->tok_norm, m->eps, T);
    uint32_t blocks[INK_MAXB], bank[INK_MAXB];
    int nb = 0, nstore = 0, nbank = 0, S0 = m->loop_start, S1 = m->loop_end;
    for (int il = 0; il < S0; il++) layer_enc(&b, il, il, il, blocks, &nb, &nstore, 0);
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
            layer_enc(&b, ip, ip, slot, blocks, &nb, &nstore, pass_i > 0);
        }
    }
    for (int il = S1; il < m->n_phys; il++) layer_enc(&b, il, il, il, blocks, &nb, &nstore, 0);
    stage(&b, 0, "pre");
    uint32_t last = (T - 1) * E, lb[INK_MAXB];   // the head: only the block's last token
    for (int i = 0; i < nb; i++) lb[i] = blocks[i] + last;
    mix(&b, lb, nb, ig->cur + last, ig->out_q, 1, 1, ig->o, 1);
    rmsn(&b, ig->o, E, ig->o, E, ig->out_norm, m->eps, 1);
    matmul(&b, &m->output, ig->o, ig->logits, 1, 0, 0);
    stage(&b, 10, "head");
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
        if (eval_block(m, tok + i, n - i < INK_T ? n - i : INK_T)) return NULL;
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
    ig->y = region(&top, Tm * E); ig->o = region(&top, E); ig->logits = region(&top, m->n_vocab_pad);
    ig->part = region(&top, (size_t)m->n_head * IDS_MAX * (m->D + 2));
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
    for (int s = 0; s < m->n_slot; s++) {
        int il = s < m->n_phys ? s : m->loop_start + (s - m->n_phys) % (m->loop_end - m->loop_start);
        ig->cells[s] = m->L[il].swa && m->n_swa + INK_T < m->n_ctx ? m->n_swa + INK_T : m->n_ctx;
        // shared: snapshots copy rows with memcpy
        ig->kc[s] = [g->dev newBufferWithLength:kv_row(m) * ig->cells[s] options:MTLResourceStorageModeShared];
        ig->vc[s] = [g->dev newBufferWithLength:kv_row(m) * ig->cells[s] options:MTLResourceStorageModeShared];
        if (!ig->kc[s] || !ig->vc[s]) { fprintf(stderr, "inkling2 GPU: K/V cache allocation failed (n_ctx %d)\n", m->n_ctx); exit(1); }
    }
}

int ink2_gpu_init(ink2 *m) {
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
    return 0;
}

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
