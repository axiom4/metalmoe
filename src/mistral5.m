// Mistral 5 forward pass on Metal, blocks of up to M5_T tokens, one command buffer per block. Same graph as llama.cpp
// src/models/nemochonk.cpp. Own kernels in src/kernels/mistral5.metal; shared: the matmuls, the causal conv, the
// attention (attn / fa with one-cell pools, no gate), the expert lists and the expert cache.
#include "mistral5.h"
#include "metal_gpu.h"
#include "quant.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// a prefill block goes through most experts of every layer, whatever its length: long blocks share the file reads (8192
// tokens of text, measured: 4096 is 1.2-1.3 times as fast as 2048)
#define M5_T 4096
#define M5_SB 256   // tokens the indexer selects for at once: its scores take n_ctx floats per token
#define NONE (~0u)
#define DRAFTS (MI5_SPEC_MAX - 1)
#define PAUSE 128   // plain steps after drafts that did not pay, see mi5_spec_next
#define PEND (PAUSE + MI5_SPEC_MAX + 1)

typedef struct {
    int attn, dense, moe;   // moe: index among the MoE layers, -1 none
    W wq, wk, wv, wo, wg, alpha, beta;                        // DeltaProduct (wg, alpha, beta) or attention
    W iq, ik, iw;                                             // indexer
    W up, down, router, ldown, lup, eup, edown;               // FFN (dense, or the shared expert), MoE
    uint32_t norm, ffn_norm, pre_norm, routed_norm, bias;     // offsets in S
    uint32_t conv, dtb, a, nw, iqn, iqb, ikn, ikb;
    float ar[3], aw[3], am[9], fr[3], fw[3], fm[9], mr[3];    // stream read, write and mix weights
} m5_layer;

struct mi5 {
    gguf f[MAX_SHARDS]; int nf; tokenizer *tok;
    int n_layer, E, NH, D, FF, n_vocab, n_ctx, n_past;
    int NE, K, L, EF, n_moe, bias_logit;                      // experts, per token, latent size, expert width
    int IH, ID, top;                                          // indexer heads, dim, cells attended
    int SH, SD, SV, C, CK;                                    // DeltaProduct heads, key and value dims, conv channels, width
    float eps, ln_eps, w_scale, decay_min;
    W tok_embd, output; uint32_t out_norm; float hr[3];
    int n_all; m5_layer l[MAX_LAYERS];                        // n_all: n_layer, and the MTP head as one more layer
    // MTP head. Its entry at position p takes the token there and the trunk's output row of p - 1. mt.n: positions whose
    // entries are done; those from there to n_past, at most PEND - 1, are left for the next pass: their tokens are in mt.tok,
    // the output rows from mt.n - 1 on at hp.
    W eh; uint32_t enorm, hnorm, head_norm, em, cat, hp, i_pick;
    struct { int32_t n, tok[PEND]; } mt;
    float win; int pause, all;                                // mi5_spec_next: what drafting gained lately, plain steps to go; every draft is verified
    id<MTLBuffer> ck_conv[MAX_LAYERS], ck_ssm[MAX_LAYERS];    // recurrent states after each token of a verify block but the last
    int back;                                                 // the one n_past is at, -1: the states themselves
    float *logits;
    gpu g; size_t s_top; float *s_tmp;
    uint32_t st, x, xr, u, u2, lgt;
    uint32_t cin, cout, al, be, gt, o, gg, bb, aq;            // DeltaProduct (cin holds the per-head q, k, v after the conv)
    uint32_t q, k, v, att, lnq, iqv, ikv, iwv;                // attention
    uint32_t rl, w, lat, ea, eo, ls, sa;                      // MoE
    id<MTLBuffer> conv[MAX_LAYERS], ssm[MAX_LAYERS], kc[MAX_LAYERS], vc[MAX_LAYERS], ikc[MAX_LAYERS];
};

static void need(int ok, const char *what) { if (!ok) { fprintf(stderr, "bad nemochonk model: %s\n", what); exit(1); } }

int mi5_is_model(const char *path) {
    gguf f; if (gguf_open(&f, path)) return 0;
    const gkv *a = gguf_find(&f, "general.architecture");
    return a && a->type == GT_STR && a->v.s.n == 9 && !memcmp(a->v.s.s, "nemochonk", 9);   // shortcut: the map stays (the server opens it once more)
}

// ---------------------------------------------------------------- loading
#define A "nemochonk."
static const gkv *key(mi5 *m, const char *k) { const gkv *v = gguf_find(&m->f[0], k); need(v != NULL, k); return v; }
static int ku(mi5 *m, const char *k) { const gkv *v = key(m, k); need(v->type != GT_ARR && v->type != GT_STR && v->type != GT_F32 && v->type != GT_F64 && v->v.u < 1u << 30, k); return (int)v->v.u; }
static float kf(mi5 *m, const char *k) { const gkv *v = key(m, k); need(v->type == GT_F32 || v->type == GT_F64, k); return (float)v->v.f; }
static int karr(mi5 *m, const char *k, int i) {   // element i of an integer array of n_layer, or the one value of every layer
    const gkv *v = key(m, k);
    if (v->type != GT_ARR) return ku(m, k);
    need((v->v.a.et == GT_I32 || v->v.a.et == GT_U32) && v->v.a.n >= (uint64_t)m->n_layer, k);
    int32_t x; memcpy(&x, v->v.a.p + 4 * (size_t)i, 4); need(x >= 0, k); return x;
}
static W get(mi5 *m, const char *name, int64_t ne0, int64_t ne1, int64_t ne2) {
    const gtensor *t = NULL;
    for (int s = 0; !t && s < m->nf; s++) t = gguf_tensor(&m->f[s], name);
    if (!t) { fprintf(stderr, "bad nemochonk model: missing tensor %s\n", name); exit(1); }
    if ((int64_t)t->ne[0] != ne0 || (int64_t)t->ne[1] != ne1 || (int64_t)t->ne[2] != ne2) {
        fprintf(stderr, "bad nemochonk model: %s is [%llu,%llu,%llu], expected [%lld,%lld,%lld]\n", name, (unsigned long long)t->ne[0],
                (unsigned long long)t->ne[1], (unsigned long long)t->ne[2], (long long)ne0, (long long)ne1, (long long)ne2);
        exit(1);
    }
    if (!row_bytes(t->type, ne0)) { fprintf(stderr, "bad nemochonk model: %s: unsupported weight type %u\n", name, t->type); exit(1); }
    return (W){ t->data, t->type, ne0, ne1, ne2 };
}
static W getl(mi5 *m, int il, const char *suf, int64_t ne0, int64_t ne1) {
    char n[128]; snprintf(n, sizeof n, "blk.%d.%s", il, suf); return get(m, n, ne0, ne1, 1);
}
static uint32_t region(size_t *top, size_t n) { uint32_t o = (uint32_t)*top; *top += (n + 63) & ~(size_t)63; return o; }
// a small weight, dequantized into S
static uint32_t small(mi5 *m, W w) {
    uint32_t o = region(&m->s_top, w.ne0 * w.ne1);
    if (!(m->s_tmp = realloc(m->s_tmp, m->s_top * 4))) abort();
    dequant_row(w.type, w.d, m->s_tmp + o, w.ne0 * w.ne1);
    return o;
}
static void few(W w, float *out) { dequant_row(w.type, w.d, out, w.ne0 * w.ne1); }

// ---------------------------------------------------------------- encoding helpers (as in glimmer.m)
typedef struct { mi5 *m; gpu *g; id<MTLCommandBuffer> cb; id<MTLComputeCommandEncoder> e; int T, pos0, par, first, ckpt; uint32_t packed; } pass;
static void open_enc(pass *b) { b->e = [b->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; }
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
// dispatches between par_begin and par_end are independent; matmuls among them that read the same x pack it once
static void par_begin(pass *b) { b->par = 1; b->first = 1; b->packed = NONE; }
static void par_end(pass *b) { b->par = 0; }

static double prof_t[8]; static const char *prof_n[8]; static int prof_on = -1;
static void stage(pass *b, int id, const char *name) {
    if (prof_on < 0) prof_on = getenv("METALMOE_PROF") != NULL;
    if (!prof_on) return;
    double t = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;   // for a buffer that starts with a wait: it reports no start time
    [b->e endEncoding]; [b->cb commit]; [b->cb waitUntilCompleted];
    prof_n[id] = name; prof_t[id] += b->cb.GPUEndTime - (b->cb.GPUStartTime > t ? b->cb.GPUStartTime : t);
    b->cb = [b->g->cq commandBuffer]; open_enc(b);
}
void mi5_prof_dump(void) {
    for (int i = 0; i < 8; i++) if (prof_n[i]) fprintf(stderr, "  %-10s %8.1f ms\n", prof_n[i], prof_t[i] * 1e3);
    memset(prof_t, 0, sizeof prof_t);
}

// Y[T][ne1] = X[T][ne0] W^T, rows of Y ys floats apart (0: ne1). f32: no half activations (discrete choices follow)
static void matmul(pass *b, const W *w, uint32_t x, uint32_t y, uint32_t ys, int f32) {
    gpu *g = b->g; int T = b->T, wt = wtype(w->type);
    wchunk *c = chunk_of(g, w);
    uint32_t n_in = (uint32_t)w->ne0, no = (uint32_t)w->ne1;
    uint64_t off = (uint64_t)((const uint8_t *)w->d - c->base);
    if (!ys) ys = no;
    bool tensor = T > MV_MAX_T && g->tensor_mm && !f32;
    if (tensor && !(b->par && b->packed == x)) {
        PK p = { .n_in = n_in, .rows = (uint32_t)T, .x_off = x, .x_stride = n_in, .prow_off = g->i_prow, .x_div = 1 };
        if (b->par) b->first = 1;   // xh may still be read by the matmuls of another x
        bind(b, 0, g->act); bind(b, 1, g->I); ARGS(b, 2, p); bind(b, 3, g->xh);
        grid(b, g->pack_half, (NSUInteger)T * n_in / 4);
        b->packed = x; b->first = 1;   // the matmuls wait for it
    }
    bind(b, 0, c->buf); bind(b, 1, g->act); bind(b, 2, g->I);
    if (T <= MV_MAX_T) {
        MV p = { .n_in = n_in, .n_out = no, .w_off = off, .x_off = x, .x_stride = n_in, .y_off = y, .y_stride = ys,
                 .lanes = mv_lanes(n_in), .n_tok = T, .x_div = 1 };
        ARGS(b, 3, p);
        run(b, T <= 4 ? g->mv[wt] : g->mv8[wt], (no + 256 / p.lanes - 1) / (256 / p.lanes), 256);
        return;
    }
    MM p = { .n_in = n_in, .n_out = no, .w_off = off, .row_bytes = row_bytes(w->type, n_in), .x_off = x, .x_stride = n_in,
             .y_off = y, .y_stride = ys, .T = T, .x_div = 1 };
    ARGS(b, 3, p);
    if (tensor) { bind(b, 4, g->xh); run3(b, T <= 64 ? g->mh64[wt] : g->mh128[wt], (no + 63) / 64, T <= 64 ? 1 : (T + 127) / 128, 1, 128); }
    else run3(b, g->mm[wt], (no + 63) / 64, (T + 31) / 32, 1, 128);
}
// expert matmul over the T * K routed entries from the cache's slots: matrix mat (0 up, 1 down) of MoE layer moe,
// entry v reads x row v / x_div and writes y row v
static void expmul(pass *b, const W *w, int mat, int moe, uint32_t x, uint32_t y, uint32_t x_div) {
    gpu *g = b->g; mi5 *m = b->m; int T = b->T, wt = wtype(w->type);
    uint32_t n_in = (uint32_t)w->ne0, no = (uint32_t)w->ne1, tbl = g->i_tbl + moe * m->NE;
    uint64_t rb = row_bytes(w->type, n_in), es, at = ecache_at(g, moe, mat, &es);
    if (T > MV_MAX_T && g->tensor_mm) {
        PK p = { .n_in = n_in, .rows = (uint32_t)(T * m->K), .x_off = x, .x_stride = n_in, .use_list = 1, .prow_off = g->i_prow, .x_div = x_div };
        bind(b, 0, g->act); bind(b, 1, g->I); ARGS(b, 2, p); bind(b, 3, g->xh);
        grid(b, g->pack_half, (NSUInteger)T * m->K * n_in / 4);
    }
    bind(b, 0, g->pool); bind(b, 1, g->act); bind(b, 2, g->I);
    if (T <= MV_MAX_T) {
        MV p = { .n_in = n_in, .n_out = no, .w_off = at, .e_stride = es, .x_off = x, .x_stride = n_in, .y_off = y,
                 .y_stride = no, .lanes = mv_lanes(n_in), .n_tok = 1, .x_div = x_div, .tbl_off = tbl };
        ARGS(b, 3, p);
        run3(b, g->mv[wt], (no + 256 / p.lanes - 1) / (256 / p.lanes), (NSUInteger)T * m->K, 1, 256);
        return;
    }
    MM p = { .n_in = n_in, .n_out = no, .w_off = at, .e_stride = es, .row_bytes = rb, .x_off = x, .x_stride = n_in, .y_off = y,
             .y_stride = no, .T = T, .use_list = 1, .list_off = g->i_list, .cnt_off = g->i_cnt, .list_stride = M5_T,
             .x_div = x_div, .offs_off = g->i_offs, .tbl_off = tbl };
    ARGS(b, 3, p);
    if (g->tensor_mm) { bind(b, 4, g->xh); run3(b, g->mh64[wt], (no + 63) / 64, (T + 63) / 64, m->NE, 128); }
    else run3(b, g->mm[wt], (no + 63) / 64, (T + 31) / 32, m->NE, 128);
}
static void act(pass *b, uint32_t off, size_t n) {
    M5ACT p = { .n = (uint32_t)n, .off = off, .clamp = 16 };
    bind(b, 0, b->g->act); ARGS(b, 1, p);
    grid(b, b->g->m5_act, n);
}
// the write of the last sublayer's output (mix NULL: none) into the streams, then one or two normalised reads
static void streams(pass *b, const float *mix, const float *w, uint32_t u2, const float *r0, uint32_t g0, uint32_t x0,
                    const float *r1, uint32_t g1, uint32_t x1) {
    mi5 *m = b->m;
    M5RES p = { .T = b->T, .E = m->E, .st_off = m->st, .u_off = m->u, .u2_off = u2, .write = mix != NULL, .n_rd = r1 ? 2 : 1,
                .g_off = { g0, g1 }, .out_off = { x0, x1 }, .eps = m->eps };
    if (mix) { memcpy(p.mix, mix, sizeof p.mix); memcpy(p.w, w, sizeof p.w); }
    memcpy(p.rd, r0, 12); if (r1) memcpy(p.rd + 3, r1, 12);
    bind(b, 0, b->g->act); bind(b, 1, b->g->S); ARGS(b, 2, p);
    run(b, b->g->m5_res, b->T, 256);
}

// ---------------------------------------------------------------- layer parts
// Gated DeltaProduct: x -> u
static void gdp(pass *b, int il) {
    mi5 *m = b->m; gpu *g = b->g; const m5_layer *l = &m->l[il]; int T = b->T;
    uint32_t H = m->SH, qd = H * m->SD, kd = qd * M5_R;
    par_begin(b);
    matmul(b, &l->wq, m->x, m->cin, m->C, 0); matmul(b, &l->wk, m->x, m->cin + qd, m->C, 0); matmul(b, &l->wv, m->x, m->cin + qd + kd, m->C, 0);
    matmul(b, &l->alpha, m->x, m->al, 0, 0); matmul(b, &l->beta, m->x, m->be, 0, 0); matmul(b, &l->wg, m->x, m->gt, 0, 0);
    par_end(b);
    LIN c = { .C = m->C, .K = m->CK, .QZ = m->C, .T = T, .x_off = m->cin, .out_off = m->cout, .w_off = l->conv, .ckpt = b->ckpt };
    bind(b, 0, g->act); bind(b, 1, g->S); bind(b, 2, m->conv[il]); ARGS(b, 3, c); bind(b, 4, b->ckpt ? m->ck_conv[il] : m->conv[il]);
    grid(b, g->ssm_conv, m->C);
    uint32_t kk = m->cin + T * qd, vv = kk + T * kd;   // q, k, v per head fill the conv input again, W and U the conv output
    M5GDP p = { .T = T, .C = m->C, .H = H, .D = m->SD, .V = m->SV, .in_off = m->cout, .q_off = m->cin, .k_off = kk, .v_off = vv,
                .be_off = m->bb, .g_off = m->gg, .al_off = m->al, .bl_off = m->be, .gate_off = m->gt, .o_off = m->o, .dtb_off = l->dtb,
                .a_off = l->a, .nw_off = l->nw, .w_s = m->cout, .u_s = m->cout + T * kd, .aq_s = m->aq, .ckpt = b->ckpt, .eps = m->eps, .decay_min = m->decay_min };
    bind(b, 0, g->act); bind(b, 1, g->S); ARGS(b, 2, p); bind(b, 3, m->ssm[il]); bind(b, 4, b->ckpt ? m->ck_ssm[il] : m->ssm[il]);
    run(b, g->m5_gdp_in, (NSUInteger)T * H, 128);
    if (T > MV_MAX_T && g->tensor_mm) {
        run(b, g->m5_gdp_prep, (NSUInteger)((T + M5_CT - 1) / M5_CT) * H, 128);
        run(b, g->m5_gdp_chunk, H * (m->SV / 32), 128);
        run(b, g->m5_gdp_norm, (NSUInteger)T * H, m->SV);
    } else run(b, g->m5_gdp_rule, H, 4 * m->SV);
    matmul(b, &l->wo, m->o, m->u, 0, 0);
    stage(b, 1, "gdp");
}
// multi-query attention over the cells the indexer keeps: x -> u
static void mqa(pass *b, int il) {
    mi5 *m = b->m; gpu *g = b->g; const m5_layer *l = &m->l[il]; int T = b->T, n = b->pos0 + T;
    par_begin(b);
    matmul(b, &l->wq, m->x, m->q, 0, 0); matmul(b, &l->wk, m->x, m->k, 0, 0); matmul(b, &l->wv, m->x, m->v, 0, 0);
    matmul(b, &l->ik, m->x, m->ikv, 0, 1); if (n > m->top) matmul(b, &l->iw, m->x, m->iwv, 0, 1);
    par_end(b);
    M5LN ln = { .n = m->ID, .x_off = m->ikv, .y_off = m->ikv, .w_off = l->ikn, .b_off = l->ikb, .eps = m->ln_eps };
    bind(b, 0, g->act); bind(b, 1, g->S); ARGS(b, 2, ln);
    run(b, g->m5_ln, T, 256);
    M5KV kv = { .T = T, .D = m->D, .QD = m->NH * m->D, .pos0 = b->pos0, .q_off = m->q, .k_off = m->k, .v_off = m->v };
    M5KV ik = { .T = T, .D = m->ID, .pos0 = b->pos0, .k_off = m->ikv };
    ARGS(b, 1, kv); bind(b, 2, m->kc[il]); bind(b, 3, m->vc[il]); bind(b, 4, g->xh);
    grid(b, g->m5_kv, (NSUInteger)T * m->NH * m->D);
    ARGS(b, 1, ik); bind(b, 2, m->ikc[il]);
    grid(b, g->m5_ikey, (NSUInteger)T * m->ID);
    if (n > m->top) {
        // the matmul below packs its x into xh, which holds q for the attention: it runs on f32 (discrete choices follow)
        ln = (M5LN){ .n = m->E, .x_off = m->x, .y_off = m->lnq, .w_off = l->iqn, .b_off = l->iqb, .eps = m->ln_eps };
        bind(b, 1, g->S); ARGS(b, 2, ln);
        run(b, g->m5_ln, T, 256);
        matmul(b, &l->iq, m->lnq, m->iqv, 0, 1);
        for (int t0 = 0; t0 < T; t0 += M5_SB) {
            int nt = T - t0 < M5_SB ? T - t0 : M5_SB;
            M5SEL s = { .t0 = t0, .nt = nt, .n = n, .pos0 = b->pos0, .NH = m->IH, .D = m->ID, .top = m->top, .nw = g->nw, .q_off = m->iqv, .w_off = m->iwv,
                        .sc_stride = m->n_ctx, .scale = 1 / sqrtf((float)m->IH * m->ID) };
            bind(b, 0, g->act); bind(b, 1, m->ikc[il]); bind(b, 2, g->sc); ARGS(b, 3, s); bind(b, 4, g->sel);
            if (T <= MV_MAX_T) grid(b, g->m5_score1, n); else run3(b, g->m5_score, (n + 31) / 32, (nt + 63) / 64, 1, 128);
            run(b, g->m5_select, nt, 1024);
        }
    }
    stage(b, 2, "indexer");
    ATT p = { .D = m->D, .NH = m->NH, .NKV = 1, .pos0 = b->pos0, .T = T, .q_off = m->q, .gate_off = NONE, .att_off = m->att,
              .kpool = 1, .top_pools = m->top, .use_sel = n > m->top, .nw = g->nw, .n_split = 1, .split_max = 1, .part_off = g->attp, .q_sep = 1 };
    bind(b, 0, g->act); bind(b, 1, m->kc[il]); bind(b, 2, m->vc[il]); bind(b, 5, g->sel);
    if (T > MV_MAX_T && g->tensor_mm && m->D == 256 && 32 % m->NH == 0) {
        ARGS(b, 3, p); bind(b, 4, g->xh);
        run(b, p.use_sel && n > 4 * m->top ? g->fa_sparse : g->fa, (NSUInteger)(T + 32 / m->NH - 1) / (32 / m->NH), 128);
    } else {
        int QT = T >= 4 && 32 * m->NH * 4 <= 1024 ? 4 : 1;
        if (T <= MV_MAX_T) {
            p.split_keys = att_split_keys; p.split_max = att_split_max < ATT_SPLIT_CAP ? att_split_max : ATT_SPLIT_CAP;
            p.n_split = att_splits(b->pos0, T, QT, 0, p.split_keys, p.split_max);
        }
        ARGS(b, 3, p);
        run(b, g->attn, (NSUInteger)((T + QT - 1) / QT) * p.n_split, 32 * m->NH * QT);
        if (p.n_split > 1) run(b, g->attn_merge, T * m->NH, m->D);
    }
    matmul(b, &l->wo, m->att, m->u, 0, 0);
    stage(b, 3, "attn");
}
// the router on xr, and the signal that starts the reads of the experts missing from the cache
static uint64_t route(pass *b, int il) {
    mi5 *m = b->m; gpu *g = b->g; const m5_layer *l = &m->l[il];
    matmul(b, &l->router, m->xr, m->rl, 0, 1);
    M5MOE p = { .NE = m->NE, .K = m->K, .lg_off = m->rl, .ids_off = g->i_ids, .w_off = m->w, .b_off = l->bias, .bias_logit = m->bias_logit, .scale = m->w_scale };
    bind(b, 0, g->act); bind(b, 1, g->I); bind(b, 2, g->S); ARGS(b, 3, p);
    run(b, g->m5_router, b->T, m->NE);
    stage(b, 4, "router");
    [b->e endEncoding];
    uint64_t r = ecache_signal(g, b->cb, l->moe, b->T * m->K, 0);
    open_enc(b);
    return r;
}
// shared expert on x, routed experts on the latent of xr: u + u2
static void moe(pass *b, int il, uint64_t r) {
    mi5 *m = b->m; gpu *g = b->g; const m5_layer *l = &m->l[il]; int T = b->T;
    par_begin(b);
    matmul(b, &l->up, m->x, m->sa, 0, 0); matmul(b, &l->ldown, m->xr, m->lat, 0, 0);
    par_end(b);
    act(b, m->sa, (size_t)T * m->EF);
    if (T > MV_MAX_T) {
        MOE q = { .NE = m->NE, .K = m->K, .T = T, .ids_off = g->i_ids, .list_off = g->i_list, .cnt_off = g->i_cnt, .list_stride = M5_T };
        bind(b, 0, g->I); ARGS(b, 1, q);
        run(b, g->moe_lists, m->NE, 1024);
        if (g->tensor_mm) { ARGS(b, 2, g->i_offs); ARGS(b, 3, g->i_prow); run(b, g->moe_offs, 1, m->NE); }
    }
    matmul(b, &l->down, m->sa, m->u, 0, 0);
    stage(b, 5, "shared");
    [b->e endEncoding]; ecache_wait(g, b->cb, r); open_enc(b);
    expmul(b, &l->eup, 0, l->moe, m->lat, m->ea, m->K);
    act(b, m->ea, (size_t)T * m->K * m->EF);
    expmul(b, &l->edown, 1, l->moe, m->ea, m->eo, 1);
    M5MOE p = { .K = m->K, .L = m->L, .w_off = m->w, .eo_off = m->eo, .y_off = m->ls, .g_off = l->routed_norm, .eps = m->eps };
    bind(b, 0, g->act); bind(b, 1, g->S); ARGS(b, 2, p);
    run(b, g->m5_moe_sum, T, 256);
    matmul(b, &l->lup, m->ls, m->u2, 0, 0);
    stage(b, 6, "experts");
}

// layer il on the streams; *mix, *w and *u2: the write its last sublayer leaves to do, on entry the one before's
static void layer_enc(pass *b, int il, const float **mix, const float **w, uint32_t *u2) {
    mi5 *m = b->m; const m5_layer *l = &m->l[il]; uint64_t r = 0;
    streams(b, *mix, *w, *u2, l->ar, l->norm, m->x, l->moe >= 0 ? l->mr : NULL, l->pre_norm, m->xr);
    *mix = l->am; *w = l->aw; *u2 = NONE;
    if (l->moe >= 0) r = route(b, il);
    if (l->attn) mqa(b, il); else gdp(b, il);
    if (l->moe < 0 && !l->dense) return;
    streams(b, *mix, *w, *u2, l->fr, l->ffn_norm, m->x, NULL, 0, 0);
    *mix = l->fm; *w = l->fw;
    if (l->moe >= 0) { moe(b, il, r); *u2 = m->u2; return; }
    matmul(b, &l->up, m->x, m->sa, 0, 0);
    act(b, m->sa, (size_t)b->T * m->FF);
    matmul(b, &l->down, m->sa, m->u, 0, 0);
    stage(b, 0, "dense");
}
static void rmsn(pass *b, uint32_t x, uint32_t y, uint32_t w) {   // rows of x, every other row of y
    uint32_t E = b->m->E;
    IRMS p = { .n = E, .x_off = x, .xs = E, .y_off = y, .ys = 2 * E, .g_off = w, .eps = b->m->eps };
    bind(b, 0, b->g->act); bind(b, 1, b->g->S); ARGS(b, 2, p);
    run(b, b->g->ink_rms, b->T, 256);
}
static void copy_rows(pass *b, uint32_t from, uint32_t to, int n) {
    IRES p = { .T = n, .E = b->m->E, .cur_off = to, .a_off = from };
    bind(b, 0, b->g->act); ARGS(b, 1, p);
    grid(b, b->g->ink_copy, (size_t)n * b->m->E);
}
// the MTP head's entries of b->T positions from b->pos0: their tokens' embeddings in em, the output rows of the positions
// before them at h. Leaves its own output rows in x: the last one stands for the trunk's in the entry after.
static void mtp_enc(pass *b, uint32_t h) {
    mi5 *m = b->m; const float *mix = NULL, *w = NULL; uint32_t u2 = NONE;
    par_begin(b);
    rmsn(b, m->em, m->cat, m->enorm); rmsn(b, h, m->cat + m->E, m->hnorm);
    par_end(b);
    matmul(b, &m->eh, m->cat, m->st, 3 * m->E, 0);
    layer_enc(b, m->n_layer, &mix, &w, &u2);
    streams(b, mix, w, u2, m->l[m->n_layer].ar, m->head_norm, m->x, NULL, 0, 0);
}
static void embed(mi5 *m, const int32_t *tok, int T, int trunk) {   // into em (the MTP head's) and the three streams (trunk)
    float *a = m->g.act.contents; size_t erb = row_bytes(m->tok_embd.type, m->E), E = m->E;
    dispatch_apply(T, DISPATCH_APPLY_AUTO, ^(size_t t) {
        float *st = a + m->st + t * 3 * E, *em = a + m->em + t * E, *r = trunk ? st : em;
        dequant_row(m->tok_embd.type, (const uint8_t *)m->tok_embd.d + (size_t)tok[t] * erb, r, E);
        if (trunk) for (int i = 1; i < 3; i++) memcpy(st + i * E, r, E * 4);
        if (trunk && m->n_all > m->n_layer) memcpy(em, r, E * 4);
    });
}
static pass pass_open(mi5 *m, int T, int pos0) {
    pass b = { .m = m, .g = &m->g, .T = T, .pos0 = pos0 };
    b.cb = [m->g.cq commandBuffer];
    if (m->back >= 0) {   // some drafts of the last block were rejected
        id<MTLBlitCommandEncoder> bl = [b.cb blitCommandEncoder];
        for (int il = 0; il < m->n_layer; il++) if (!m->l[il].attn) {
            size_t nc = m->conv[il].length, ns = m->ssm[il].length;
            [bl copyFromBuffer:m->ck_conv[il] sourceOffset:m->back * nc toBuffer:m->conv[il] destinationOffset:0 size:nc];
            [bl copyFromBuffer:m->ck_ssm[il] sourceOffset:m->back * ns toBuffer:m->ssm[il] destinationOffset:0 size:ns];
        }
        [bl endEncoding];
        m->back = -1;
    }
    open_enc(&b);
    return b;
}
// The recurrent states change in place: a failed block loses them.
static int pass_run(pass *b) {
    [b->e endEncoding]; [b->cb commit]; [b->cb waitUntilCompleted];
    if (b->cb.status != MTLCommandBufferStatusError) return 0;
    fprintf(stderr, "Mistral 5 GPU: %s\n", b->cb.error.localizedDescription.UTF8String);
    ecache_release(b->g); mi5_reset(b->m);
    return -1;
}
static void head(pass *b, uint32_t x, int rows) {   // logits of the rows of x, in lgt
    int T = b->T;
    b->T = rows; matmul(b, &b->m->output, x, b->m->lgt, 0, 0); b->T = T;
    stage(b, 7, "head");
}

// the token after each of the first rows of lgt, for position pos on
static void picks(pass *b, const AMX *pick, int rows, int pos) {
    par_begin(b);
    for (int i = 0; i < rows; i++) {
        AMX p = *pick; p.x_off = b->m->lgt + (uint32_t)i * b->m->n_vocab; p.out_off = b->m->i_pick + i; p.pos = pos + i;
        bind(b, 0, b->g->act); bind(b, 1, b->g->I); ARGS(b, 2, p);
        run(b, b->g->argmax_row, 1, 1024);
    }
    par_end(b);
}

// T tokens at n_past and the logits of the last rows of them. pick: a step of mi5_spec_next, with the token after every row;
// the recurrent states are kept after each token and the MTP entries are left to do. Else those run too.
static int eval_block(mi5 *m, const int32_t *tok, int T, int rows, const AMX *pick) {
    embed(m, tok, T, 1);
    pass b = pass_open(m, T, m->n_past);
    b.ckpt = pick ? T - 1 : 0;
    const float *mix = NULL, *w = NULL; uint32_t u2 = NONE, last = m->x + (uint32_t)(T - 1) * m->E;
    for (int il = 0; il < m->n_layer; il++) layer_enc(&b, il, &mix, &w, &u2);
    streams(&b, mix, w, u2, m->hr, m->out_norm, m->x, NULL, 0, 0);
    if (rows) head(&b, last - (uint32_t)(rows - 1) * m->E, rows);
    if (pick) { picks(&b, pick, rows, b.pos0 + 1); copy_rows(&b, m->x, m->hp + (uint32_t)(b.pos0 + 1 - m->mt.n) * m->E, T); }
    else if (m->n_all > m->n_layer) { copy_rows(&b, m->hp, m->x - m->E, 1); copy_rows(&b, last, m->hp, 1); mtp_enc(&b, m->x - m->E); }
    if (pass_run(&b)) return -1;
    m->n_past += T;
    if (!pick) m->mt.n = m->n_past;
    return 0;
}

static int settle(mi5 *m) {   // the MTP entries that steps of mi5_spec_next left to do
    int n = m->n_all > m->n_layer ? m->n_past - m->mt.n : 0;
    if (!n) return 0;
    embed(m, m->mt.tok, n, 0);
    pass b = pass_open(m, n, m->mt.n);
    mtp_enc(&b, m->hp); copy_rows(&b, m->hp + (uint32_t)n * m->E, m->hp, 1);
    if (pass_run(&b)) return -1;
    m->mt.n = m->n_past;
    return 0;
}

float *mi5_eval_gpu(mi5 *m, const int32_t *tok, int n) {
    if (n <= 0 || m->n_past + n > m->n_ctx) return NULL;
    for (int i = 0; i < n; i++) if (tok[i] < 0 || tok[i] >= m->n_vocab) return NULL;
    @autoreleasepool { if (settle(m)) return NULL; }
    m->win = 0; m->pause = 0;   // another text: drafts may pay there
    for (int i = 0; i < n; i += M5_T) {
        int bad;
        @autoreleasepool { bad = eval_block(m, tok + i, n - i < M5_T ? n - i : M5_T, n - i <= M5_T, NULL); }
        if (bad) return NULL;
    }
    return memcpy(m->logits, (const float *)m->g.act.contents + m->lgt, m->n_vocab * sizeof(float));
}

// the share of the token pick in softmax(x * it)
static float share(const float *x, int n, int pick, float it) {
    float z = 0;
    for (int i = 0; i < n; i++) { float d = (x[i] - x[pick]) * it; if (d > -16) z += expf(d); }
    return 1 / z;
}
// Drafts from the MTP head, one entry each, then one block of the trunk over tok and those worth it with its own pick on
// every row. Draft and pick at a position are Gumbel-max samples with the same noise, so what is kept (the drafts up to the
// first that differs, then the pick there) is what plain decoding samples with this seed, whatever is drafted.
// What is worth it: a row more reads as many experts from the file as a plain step does, and costs 0.45 to 0.6 of its time
// (M5 Max, 9 GB of experts in memory; 0.25 with all of them there), a draft 0.14. So a draft is verified if it is likely
// right (its share of the head's distribution), another one made only after an almost sure one, and when all that does not
// pay, as on prose, PAUSE plain steps follow. The numbers are the best of a simulation over 1400 recorded steps.
int mi5_spec_next(mi5 *m, int32_t tok, float temp, float min_p, int top_k, float top_p, uint64_t seed, int32_t *out) {
    int P = m->n_past, room = m->n_ctx - P - 1, k = 0, kmax = room < DRAFTS ? room : DRAFTS, a = 0, made = 0;
    if (m->n_all == m->n_layer || room < 0 || tok < 0 || tok >= m->n_vocab) return -1;
    AMX pk = { .n = (uint32_t)m->n_vocab, .inv_temp = temp > 0 ? 1.0f / temp : 0, .cut = min_p > 0 ? logf(min_p) : -INFINITY,
               .s0 = (uint32_t)seed, .s1 = (uint32_t)(seed >> 32), .top_k = top_k > 0 ? (uint32_t)top_k : 0, .top_p = top_p > 0 && top_p < 1 ? top_p : 1 };
    const int32_t *got = (const int32_t *)m->g.I.contents + m->i_pick;
    int32_t blk[MI5_SPEC_MAX] = { tok };
    int n = P - m->mt.n + 1; uint32_t h = m->hp; float sure = 1;   // the first pass does the entries left, and tok's
    m->mt.tok[n - 1] = tok;
    if (m->pause && n < PEND - 1) m->pause--, kmax = 0;
    @autoreleasepool {
        while (k < kmax && (sure >= 0.98f || m->all)) {
            embed(m, k ? blk + k : m->mt.tok, n, 0);
            pass b = pass_open(m, n, k ? P + k : m->mt.n);
            mtp_enc(&b, h);
            h = m->x + (uint32_t)(n - 1) * m->E;   // where the head left the output row the next entry takes
            head(&b, h, 1); picks(&b, &pk, 1, P + k + 1);
            if (pass_run(&b)) return -1;
            made++; n = 1; m->mt.n = P + 1;
            sure *= share((const float *)m->g.act.contents + m->lgt, m->n_vocab, got[0], temp > 0 ? 1 / temp : 1);
            if (sure < 0.7f && !m->all) break;
            blk[++k] = got[0];
        }
        if (eval_block(m, blk, k + 1, k + 1, &pk)) return -1;
    }
    do out[a] = got[a]; while (a++ < k && out[a - 1] == blk[a]);
    m->back = a <= k ? a - 1 : -1;
    m->n_past = P + a;
    if (!made) return a;
    memcpy(m->mt.tok, blk + 1, (a - 1) * sizeof *blk);
    m->win += (a - 1 - 0.55f * k - 0.14f * made - m->win) / 32;
    if (m->win < -0.05f && !m->all) m->win = 0, m->pause = PAUSE;
    return a;
}

// ---------------------------------------------------------------- setup
// stream weights, 3 x cols; the MTP head (layer n_layer) has none: its residual is the first stream alone
static void hc(mi5 *m, int il, const char *name, int cols, float *out) {
    if (il < m->n_layer) few(getl(m, il, name, 3, cols), out);
    else for (int i = 0; i < 3 * cols; i++) out[i] = i % 4 == 0;
}
static void load_layer(mi5 *m, int il) {
    m5_layer *l = &m->l[il]; int E = m->E, trunk = il < m->n_layer;   // else the MTP head: attention and MoE
    l->attn = trunk ? karr(m, A "attention.head_count_kv", il) : 1; need(l->attn <= 1, "K/V heads");
    l->norm = small(m, getl(m, il, "attn_norm.weight", E, 1));
    hc(m, il, "hc_attn_read.weight", 1, l->ar); hc(m, il, "hc_attn_write.weight", 1, l->aw); hc(m, il, "hc_attn_mix.weight", 3, l->am);
    if (l->attn) {
        int QD = m->NH * m->D;
        l->wq = getl(m, il, "attn_q.weight", E, QD); l->wk = getl(m, il, "attn_k.weight", E, m->D); l->wv = getl(m, il, "attn_v.weight", E, m->D);
        l->wo = getl(m, il, "attn_output.weight", QD, E);
        l->iq = getl(m, il, "indexer.attn_q_b.weight", E, m->IH * m->ID); l->ik = getl(m, il, "indexer.attn_k.weight", E, m->ID); l->iw = getl(m, il, "indexer.proj.weight", E, m->IH);
        l->iqn = small(m, getl(m, il, "indexer.q_norm.weight", E, 1)); l->iqb = small(m, getl(m, il, "indexer.q_norm.bias", E, 1));
        l->ikn = small(m, getl(m, il, "indexer.k_norm.weight", m->ID, 1)); l->ikb = small(m, getl(m, il, "indexer.k_norm.bias", m->ID, 1));
    } else {
        int H = m->SH, QD = H * m->SD, VD = H * m->SV;
        l->wq = getl(m, il, "attn_q.weight", E, QD); l->wk = getl(m, il, "attn_k.weight", E, QD * M5_R); l->wv = getl(m, il, "attn_v.weight", E, VD * M5_R);
        l->wo = getl(m, il, "attn_output.weight", VD, E); l->wg = getl(m, il, "attn_gate.weight", E, VD);
        l->alpha = getl(m, il, "ssm_alpha.weight", E, H); l->beta = getl(m, il, "ssm_beta.weight", E, H * M5_R);
        l->conv = small(m, getl(m, il, "ssm_conv1d.weight", m->CK, m->C));
        l->dtb = small(m, getl(m, il, "ssm_dt.bias", H, 1)); l->a = small(m, getl(m, il, "ssm_a.weight", H, 1)); l->nw = small(m, getl(m, il, "ssm_norm.weight", VD, 1));
    }
    int ef = trunk ? karr(m, A "expert_feed_forward_length", il) : m->EF, ff = trunk ? karr(m, A "feed_forward_length", il) : 0;
    need(!(ef && ff) && (!ef || ef == m->EF) && (!ff || ff == m->FF), "FFN sizes differ between layers");
    l->dense = ff > 0; l->moe = ef ? m->n_moe++ : -1;
    if (!ff && !ef) return;
    l->ffn_norm = small(m, getl(m, il, "ffn_norm.weight", E, 1));
    hc(m, il, "hc_ffn_read.weight", 1, l->fr); hc(m, il, "hc_ffn_write.weight", 1, l->fw); hc(m, il, "hc_ffn_mix.weight", 3, l->fm);
    if (ff) { l->up = getl(m, il, "ffn_up.weight", E, ff); l->down = getl(m, il, "ffn_down.weight", ff, E); return; }
    hc(m, il, "hc_moe_read.weight", 1, l->mr);
    l->pre_norm = small(m, getl(m, il, "ffn_pre_exp_norm.weight", E, 1)); l->routed_norm = small(m, getl(m, il, "ffn_routed_norm.weight", m->L, 1));
    l->bias = small(m, getl(m, il, "exp_probs_b.bias", m->NE, 1));
    l->router = getl(m, il, "ffn_gate_inp.weight", E, m->NE);
    l->ldown = getl(m, il, "ffn_latent_down.weight", E, m->L); l->lup = getl(m, il, "ffn_latent_up.weight", m->L, E);
    l->up = getl(m, il, "ffn_up_shexp.weight", E, ef); l->down = getl(m, il, "ffn_down_shexp.weight", ef, E);
    char n[64];
    snprintf(n, sizeof n, "blk.%d.ffn_up_exps.weight", il); l->eup = get(m, n, m->L, ef, m->NE);
    snprintf(n, sizeof n, "blk.%d.ffn_down_exps.weight", il); l->edown = get(m, n, ef, m->L, m->NE);
}
static id<MTLBuffer> buf(gpu *g, size_t len, const char *what) {
    id<MTLBuffer> b = [g->dev newBufferWithLength:len options:MTLResourceStorageModeShared];
    if (!b) { fprintf(stderr, "cannot allocate %s (%zu MB): lower n_ctx\n", what, len >> 20); exit(1); }
    return b;
}

mi5 *mi5_load(const char *path, const char *mtp, int n_ctx) {
    mi5 *m = calloc(1, sizeof *m);
    if (!m || !(m->nf = gguf_open_all(m->f, MAX_SHARDS, path))) { free(m); return NULL; }
    m->all = getenv("METALMOE_DRAFTS_ALL") != NULL;
    int nt_f = m->nf;   // the trunk's files; the MTP head's layer comes from one more
    if (mtp && (m->nf == MAX_SHARDS || !mi5_is_model(mtp) || gguf_open(&m->f[m->nf++], mtp))) { fprintf(stderr, "%s: not an MTP head of this model\n", mtp); free(m); return NULL; }
    m->n_layer = ku(m, A "block_count"); m->n_all = m->n_layer + (mtp != NULL); need(m->n_layer > 0 && m->n_all <= MAX_LAYERS, "layer count");
    m->E = ku(m, A "embedding_length"); m->NH = karr(m, A "attention.head_count", 0); m->D = ku(m, A "attention.key_length");
    m->NE = ku(m, A "expert_count"); m->K = karr(m, A "expert_used_count", 0); m->L = ku(m, A "moe_latent_size");
    m->IH = ku(m, A "attention.indexer.head_count"); m->ID = ku(m, A "attention.indexer.key_length"); m->top = ku(m, A "attention.indexer.top_k");
    m->SH = ku(m, A "ssm.group_count"); m->SD = ku(m, A "ssm.state_size"); m->CK = ku(m, A "ssm.conv_kernel");
    m->eps = kf(m, A "attention.layer_norm_rms_epsilon"); m->ln_eps = kf(m, A "attention.layer_norm_epsilon");
    m->w_scale = kf(m, A "expert_weights_scale");
    m->decay_min = gguf_find(&m->f[0], A "ssm.decay_min") ? kf(m, A "ssm.decay_min") : 0;
    for (int il = 0; il < m->n_layer; il++) {
        int a = karr(m, A "expert_feed_forward_length", il), c = karr(m, A "feed_forward_length", il);
        if (a) m->EF = a;
        if (c) m->FF = c;
    }
    const gkv *bs = key(m, A "router_bias_space"), *wn = key(m, A "expert_weights_norm");
    need(bs->type == GT_STR && bs->v.s.n == 5 && (!memcmp(bs->v.s.s, "score", 5) || !memcmp(bs->v.s.s, "logit", 5)), "router bias space");
    m->bias_logit = bs->v.s.s[0] == 'l';
    need(m->SH > 0, "DeltaProduct heads");
    m->SV = ku(m, A "ssm.inner_size") / m->SH; m->C = m->SH * (m->SD + M5_R * (m->SD + m->SV));
    int E = m->E;
    // what the kernels handle
    need(E % 256 == 0 && E <= 32 * 256 && m->NH > 0 && m->NH <= 32 && m->D % 32 == 0 && m->D <= 256 && ku(m, A "attention.value_length") == m->D, "attention sizes");
    need(m->SD == 128 && m->SV == 64 && ku(m, A "ssm.inner_size") == m->SH * 64 && ku(m, A "ssm.time_step_rank") == m->SH && m->CK == 4 && ku(m, A "hyper_connection.count") == 3, "DeltaProduct sizes");
    need(m->NE % 32 == 0 && m->NE > 0 && m->NE <= 1024 && m->K > 0 && m->K <= m->NE && m->L > 0 && m->L % 64 == 0 && m->L <= 32 * 256 && m->EF % 64 == 0 && m->EF > 0 && m->FF % 64 == 0, "MoE sizes");
    need(wn->v.u == 1 && ku(m, A "expert_gating_func") == 2 && ku(m, A "expert_shared_count") == 1, "MoE options");
    need(m->IH * m->ID <= 1024 && m->IH * m->ID % 64 == 0 && m->ID % 32 == 0 && m->ID > 0 && m->ID <= 128 && m->top > 0, "indexer sizes");
    m->tok = tok_load(&m->f[0]); need(m->tok != NULL, "tokenizer");
    m->n_vocab = tok_n_vocab(m->tok); m->n_ctx = n_ctx;
    m->tok_embd = get(m, "token_embd.weight", E, m->n_vocab, 1); m->output = get(m, "output.weight", E, m->n_vocab, 1);
    m->out_norm = small(m, get(m, "output_norm.weight", E, 1, 1)); few(get(m, "hc_head_read.weight", 3, 1, 1), m->hr);
    for (int il = 0; il < m->n_all; il++) load_layer(m, il);
    if (mtp) {
        m->eh = getl(m, m->n_layer, "nextn.eh_proj.weight", 2 * E, E); m->head_norm = small(m, getl(m, m->n_layer, "nextn.shared_head_norm.weight", E, 1));
        m->enorm = small(m, getl(m, m->n_layer, "nextn.enorm.weight", E, 1)); m->hnorm = small(m, getl(m, m->n_layer, "nextn.hnorm.weight", E, 1));
    }
    need(m->n_moe > 0, "no MoE layers");
    m->logits = calloc(m->n_vocab, sizeof(float)); need(m->logits != NULL, "out of memory");

    gpu *g = &m->g;
    g->dev = MTLCreateSystemDefaultDevice();
    if (!g->dev) return NULL;
    g->cq = [g->dev newCommandQueue];
    if (load_pipelines(g)) return NULL;
    for (int s = 0; s < m->nf; s++) {
        const gtensor **ts = malloc((m->f[s].n_tensors + 1) * sizeof *ts); int nt = 0;
        for (uint64_t i = 0; i < m->f[s].n_tensors; i++) {   // the experts go through the cache, the embeddings are read by the CPU
            const gtensor *t = &m->f[s].t[i];
            if (s >= nt_f && strncmp(t->name, "blk.", 4)) continue;   // the MTP file's copies of the trunk's embeddings and head
            if (t->ne[1] > 1 && t->data != m->tok_embd.d && !strstr(t->name, "_exps.") && !strstr(t->name, "ssm_conv1d")) ts[nt++] = t;
        }
        map_tensors(g, &m->f[s], ts, nt);
        free(ts);
    }
    g->S = [g->dev newBufferWithBytes:m->s_tmp length:m->s_top * 4 options:MTLResourceStorageModeShared];
    free(m->s_tmp); m->s_tmp = NULL;

    // scratch for M5_T tokens; the recurrent, attention and MoE stages of a layer never hold values together
    size_t top = 0, base, end;
#define TZ(n) region(&top, (size_t)(n) * M5_T)
    size_t QD = (size_t)m->NH * m->D, VD = (size_t)m->SH * m->SV, SA = m->EF > m->FF ? m->EF : m->FF;
    m->st = TZ(3 * E); m->x = region(&top, E) + E; TZ(E); m->xr = TZ(E); m->u = TZ(E); m->u2 = TZ(E); m->w = TZ(m->K);   // one row before x: see eval_block
    m->lgt = region(&top, (size_t)m->n_vocab * (mtp ? MI5_SPEC_MAX : 1));
    if (mtp) m->em = TZ(E), m->hp = region(&top, (size_t)PEND * E);
    base = end = top;
    m->cin = TZ(m->C); m->cout = TZ(m->C); m->al = TZ(m->SH); m->be = TZ(m->SH * M5_R); m->gt = TZ(VD); m->o = TZ(VD);
    m->gg = TZ(m->SH); m->bb = TZ(m->SH * M5_R); m->aq = TZ(m->SH * M5_GC);
    end = top; top = base;
    m->q = TZ(QD); m->k = TZ(m->D); m->v = TZ(m->D); m->att = TZ(QD); m->lnq = TZ(E); m->iqv = TZ(m->IH * m->ID); m->ikv = TZ(m->ID); m->iwv = TZ(m->IH);
    g->attp = region(&top, (size_t)MV_MAX_T * m->NH * ATT_SPLIT_CAP * (m->D + 2));
    if (top > end) end = top;
    top = base;
    m->rl = TZ(m->NE); m->lat = TZ(m->L); m->ea = TZ((size_t)m->K * m->EF); m->eo = TZ((size_t)m->K * m->L); m->ls = TZ(m->L); m->sa = TZ(SA);
    if (top > end) end = top;
    top = base;
    if (mtp) m->cat = TZ(2 * E);
    if (top > end) end = top;
#undef TZ
    need(end < UINT32_MAX, "scratch too large");
    g->act = buf(g, end * 4, "scratch");
    size_t ti = 0, TK = (size_t)M5_T * m->K;
    g->i_ids = region(&ti, TK); g->i_pred = g->i_ids; g->i_list = region(&ti, (size_t)m->NE * M5_T); g->i_cnt = region(&ti, m->NE);
    g->i_offs = region(&ti, m->NE); g->i_prow = region(&ti, TK); g->i_tbl = region(&ti, (size_t)m->n_moe * m->NE); m->i_pick = region(&ti, MI5_SPEC_MAX);
    g->I = buf(g, ti * 4, "expert lists");
    size_t xw[] = { 2 * E, QD, VD, SA, (size_t)m->K * m->EF, (size_t)m->K * m->L }, xin = 0;
    for (int i = 0; i < 6; i++) if (xw[i] > xin) xin = xw[i];
    g->xh = [g->dev newBufferWithLength:2 * M5_T * xin options:MTLResourceStorageModePrivate];
    g->nw = (uint32_t)(n_ctx + 31) / 32;
    g->sel = [g->dev newBufferWithLength:(size_t)M5_T * g->nw * 4 options:MTLResourceStorageModePrivate];
    g->sc = [g->dev newBufferWithLength:(size_t)M5_SB * n_ctx * 4 options:MTLResourceStorageModePrivate];
    if (!g->xh || !g->sel || !g->sc || !g->S) { fprintf(stderr, "Mistral 5 GPU: scratch allocation failed (n_ctx %d)\n", n_ctx); return NULL; }
    for (int il = 0; il < m->n_all; il++) {   // state, shared: snapshots memcpy it
        if (m->l[il].attn) {
            m->kc[il] = buf(g, (size_t)n_ctx * m->D * 2, "K cache"); m->vc[il] = buf(g, (size_t)n_ctx * m->D * 2, "V cache");
            m->ikc[il] = buf(g, (size_t)n_ctx * m->ID * 4, "indexer keys");
        } else {
            m->conv[il] = buf(g, (size_t)(m->CK - 1) * m->C * 4, "conv state"); m->ssm[il] = buf(g, (size_t)m->SH * m->SV * m->SD * 4, "recurrent state");
            if (mtp) m->ck_conv[il] = buf(g, DRAFTS * m->conv[il].length, "conv states"), m->ck_ssm[il] = buf(g, DRAFTS * m->ssm[il].length, "recurrent states");
        }
    }
    // the weights mapped above and the buffers take their memory later, when the GPU first uses them
    ecache_src es = { .n_layer = m->n_moe, .NE = m->NE, .nm = 2, .scan = 1, .nocache = 1, .pending = g->dev.currentAllocatedSize };
    for (int il = 0; il < m->n_all; il++) {
        const m5_layer *l = &m->l[il];
        if (l->moe < 0) continue;
        size_t a = row_bytes(l->eup.type, m->L) * m->EF, c = row_bytes(l->edown.type, m->EF) * m->L;
        if (!es.mb) es.mb = a;
        if (a != es.mb || c != es.mb) { fprintf(stderr, "Mistral 5: the expert matrices must share one weight type (the MXFP4 file)\n"); return NULL; }
        for (int k = 0; k < 2; k++) {
            const uint8_t *d = k ? l->edown.d : l->eup.d;
            for (int s = 0; s < m->nf; s++) if (d >= m->f[s].map && d < m->f[s].map + m->f[s].size) es.fd[l->moe][k] = m->f[s].fd, es.off[l->moe][k] = d - m->f[s].map;
        }
    }
    size_t cache = ecache_bytes();
    ecache_start(g, &es, cache ? cache : 1);   // default: auto
    mi5_reset(m);
    return m;
}
#undef A

void mi5_reset(mi5 *m) {
    for (int il = 0; il < m->n_layer; il++) if (!m->l[il].attn) {
        memset(m->conv[il].contents, 0, m->conv[il].length); memset(m->ssm[il].contents, 0, m->ssm[il].length);
    }
    m->n_past = 0; m->back = -1; memset(&m->mt, 0, sizeof m->mt);
    if (m->n_all > m->n_layer) memset((float *)m->g.act.contents + m->hp, 0, m->E * 4);   // the output row before the first token
}
const tokenizer *mi5_tok(const mi5 *m) { return m->tok; }
int mi5_n_vocab(const mi5 *m) { return m->n_vocab; }
int mi5_n_past(const mi5 *m) { return m->n_past; }
void mi5_cache_stats(const mi5 *m, uint64_t *hits, uint64_t *loads, int *slots) { ecache_stats(&m->g, hits, loads, slots); }

// ---------------------------------------------------------------- snapshots (server prompt cache)
struct mi5_snap { int n, kv; size_t len; uint8_t *d; };
enum { SNAP_MAGIC = 0x3153354d };   // "M5S1"
// the state in one run of bytes at d: d NULL, its length only; dir 1 save, 0 restore
static size_t snap_walk(mi5 *m, uint8_t *d, int n, int kv, int save) {
    size_t at = 0;
    #define WALK(p, len) do { if (d && (len)) { if (save) memcpy(d + at, p, len); else memcpy(p, d + at, len); } at += (len); } while (0)
    for (int il = 0; il < m->n_all; il++) {
        int a = m->l[il].attn;
        id<MTLBuffer> b[3] = { a ? m->kc[il] : m->conv[il], a ? m->vc[il] : m->ssm[il], a ? m->ikc[il] : nil };
        for (int i = 0; i < 3; i++) {
            size_t len = !b[i] || (a && !kv) ? 0 : a ? b[i].length / m->n_ctx * n : b[i].length;
            uint8_t *p = b[i].contents;
            if (save && !a && len && m->back >= 0) p = (uint8_t *)(i ? m->ck_ssm : m->ck_conv)[il].contents + m->back * len;
            WALK(p, len);
        }
    }
    if (m->n_all > m->n_layer) {
        WALK(&m->mt, sizeof m->mt);
        WALK((float *)m->g.act.contents + m->hp, PEND * (size_t)m->E * 4);
    }
    #undef WALK
    return at;
}
mi5_snap *mi5_gpu_snap(mi5 *m, int kv) {
    if (!m->n_past) return NULL;
    mi5_snap *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->n = m->n_past; s->kv = kv; s->len = snap_walk(m, NULL, s->n, kv, 1);
    if (!(s->d = malloc(s->len))) { free(s); return NULL; }
    snap_walk(m, s->d, s->n, kv, 1);
    return s;
}
int mi5_gpu_restore(mi5 *m, const mi5_snap *s) {
    if (!s || s->n > m->n_ctx || s->len != snap_walk(m, NULL, s->n, s->kv, 0)) return -1;
    snap_walk(m, s->d, s->n, s->kv, 0);
    m->n_past = s->n; m->back = -1;
    int k = s->n - m->mt.n, bad = m->n_all > m->n_layer && (k < 0 || k >= PEND);   // read from a file, maybe
    for (int i = 0; !bad && m->n_all > m->n_layer && i < k; i++) bad = m->mt.tok[i] < 0 || m->mt.tok[i] >= m->n_vocab;
    if (bad) mi5_reset(m);
    return bad ? -1 : 0;
}
void mi5_snap_free(mi5_snap *s) { if (s) { free(s->d); free(s); } }
int mi5_snap_n(const mi5_snap *s) { return s->n; }
int mi5_snap_write(const mi5_snap *s, FILE *f) {
    uint32_t h[3] = { SNAP_MAGIC, (uint32_t)s->n, (uint32_t)s->kv };
    uint64_t len = s->len;
    return fwrite(h, sizeof h, 1, f) == 1 && fwrite(&len, 8, 1, f) == 1 && fwrite(s->d, 1, s->len, f) == s->len ? 0 : -1;
}
mi5_snap *mi5_snap_read(mi5 *m, FILE *f) {
    uint32_t h[3]; uint64_t len;
    if (fread(h, sizeof h, 1, f) != 1 || fread(&len, 8, 1, f) != 1 || h[0] != SNAP_MAGIC || h[2] > 1 ||
        (int)h[1] <= 0 || (int)h[1] > m->n_ctx || len != snap_walk(m, NULL, (int)h[1], (int)h[2], 0)) return NULL;
    mi5_snap *s = calloc(1, sizeof *s);
    if (!s || !(s->d = malloc(len)) || fread(s->d, 1, len, f) != len) { mi5_snap_free(s); return NULL; }
    s->n = h[1]; s->kv = h[2]; s->len = len;
    return s;
}
