// Muse Glimmer forward pass on Metal, blocks of up to GL_T tokens, one command buffer per block. Same graph as
// llama.cpp src/models/muse-glimmer.cpp. Kernels are shared: the matmuls, the Qwen4 attention (attn_prep / attn /
// attn_merge with q_sep, rope_norm, n_swa), Inkling's RMS norm and residual add, SwiGLU.
// shortcut: sliding-window layers keep a full-length K/V cache (1 KB per position and layer at 2 kv heads);
// a ring of n_swa + GL_T cells would save memory at long context.
#include "glimmer.h"
#include "metal_gpu.h"
#include "quant.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define GL_T 512
#define GL_MAXL 128
#define NONE (~0u)

typedef struct { uint32_t attn_norm, post_attn, ffn_norm, post_ffn, qn, kn; } gl_so;
typedef struct { W wq, wk, wv, wg, wo, gate, up, down; int swa; } gl_layer;

struct glim {
    gguf f; tokenizer *tok;
    int n_layer, E, H, KV, D, FF, n_vocab, n_swa, n_ctx, n_past;
    float eps, rope_base, logit_scale, softcap;
    W tok_embd, output; const float *nrm[GL_MAXL][6], *out_norm;
    gl_layer L[GL_MAXL];
    float *logits;
    vit *vit;   // the image encoder and the rows of the next <|patch|> cells, NULL: none
    // Metal
    gpu g; gl_so so[GL_MAXL]; uint32_t s_out;
    uint32_t cur, x, qf, k, v, gt, q, att, o, fa, fb, lg;
    id<MTLBuffer> kc[GL_MAXL], vc[GL_MAXL];
};

static void need(int ok, const char *what) { if (!ok) { fprintf(stderr, "bad muse-glimmer model: %s\n", what); exit(1); } }

int glim_is_model(const char *path) {
    gguf f; if (gguf_open(&f, path)) return 0;
    const gkv *a = gguf_find(&f, "general.architecture");
    return a && a->type == GT_STR && a->v.s.n == 12 && !memcmp(a->v.s.s, "muse-glimmer", 12);   // shortcut: the map stays (the server opens it once more)
}

// ---------------------------------------------------------------- loading
#define A "muse-glimmer."
static const gkv *key(glim *m, const char *k) { const gkv *v = gguf_find(&m->f, k); need(v != NULL, k); return v; }
static uint64_t ku(glim *m, const char *k) { const gkv *v = key(m, k); need(v->type != GT_ARR && v->type != GT_STR, k); return v->type == GT_F32 || v->type == GT_F64 ? (uint64_t)v->v.f : v->v.u; }
static float kf(glim *m, const char *k) { const gkv *v = key(m, k); need(v->type == GT_F32 || v->type == GT_F64, k); return (float)v->v.f; }
static W get(glim *m, const char *name, int64_t ne0, int64_t ne1) {
    const gtensor *t = gguf_tensor(&m->f, name);
    if (!t) { fprintf(stderr, "bad muse-glimmer model: missing tensor %s\n", name); exit(1); }
    if ((int64_t)t->ne[0] != ne0 || (int64_t)t->ne[1] != ne1 || t->ne[2] != 1) {
        fprintf(stderr, "bad muse-glimmer model: %s is [%llu,%llu], expected [%lld,%lld]\n", name,
                (unsigned long long)t->ne[0], (unsigned long long)t->ne[1], (long long)ne0, (long long)ne1);
        exit(1);
    }
    need(row_bytes(t->type, ne0) > 0, "weight type");
    return (W){ t->data, t->type, ne0, ne1, 1 };
}
static W getl(glim *m, int il, const char *suf, int64_t ne0, int64_t ne1) {
    char n[128]; snprintf(n, sizeof n, "blk.%d.%s", il, suf); return get(m, n, ne0, ne1);
}
static const float *getf(glim *m, int il, const char *suf, int64_t n) {
    W w = il < 0 ? get(m, suf, n, 1) : getl(m, il, suf, n, 1);
    need(w.type == 0, "norm weights must be f32");
    return w.d;
}

// ---------------------------------------------------------------- encoding helpers (as in inkling2_metal.m)
typedef struct { glim *m; gpu *g; id<MTLCommandBuffer> cb; id<MTLComputeCommandEncoder> e; int T, pos0, par, first; uint32_t packed; } pass;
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
// matmuls between par_begin and par_end are independent and read the same x: it is packed into xh once
static void par_begin(pass *b) { b->par = 1; b->first = 1; b->packed = NONE; }
static void par_end(pass *b) { b->par = 0; }

static double prof_t[8]; static const char *prof_n[8]; static int prof_on = -1;
static void stage(pass *b, int id, const char *name) {
    if (prof_on < 0) prof_on = getenv("METALMOE_PROF") != NULL;
    if (!prof_on) return;
    [b->e endEncoding]; [b->cb commit]; [b->cb waitUntilCompleted];
    prof_n[id] = name; prof_t[id] += b->cb.GPUEndTime - b->cb.GPUStartTime;
    b->cb = [b->g->cq commandBuffer]; b->e = [b->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
}
void glim_prof_dump(void) {
    for (int i = 0; i < 8; i++) if (prof_n[i]) fprintf(stderr, "  %-10s %8.1f ms\n", prof_n[i], prof_t[i] * 1e3);
    memset(prof_t, 0, sizeof prof_t);
}

// Y[T][ne1] = X[T][ne0] W^T
static void matmul(pass *b, const W *w, uint32_t x, uint32_t y) {
    gpu *g = b->g; int T = b->T;
    wchunk *c = chunk_of(g, w);
    int wt = wtype(w->type);
    uint32_t n_in = (uint32_t)w->ne0, no = (uint32_t)w->ne1;
    uint64_t off = (uint64_t)((const uint8_t *)w->d - c->base);
    bool q4 = w->type == 12, tensor = T > (q4 ? 1 : MV_MAX_T) && g->tensor_mm;   // mq32 beats the matvec from 2-3 tokens
    if (tensor && !(b->par && b->packed == x)) {
        PK p = { .n_in = n_in, .rows = (uint32_t)T, .x_off = x, .x_stride = n_in, .prow_off = g->i_prow, .x_div = 1 };
        bind(b, 0, g->act); bind(b, 1, g->I); ARGS(b, 2, p); bind(b, 3, g->xh);
        grid(b, g->pack_half, (NSUInteger)T * n_in / 4);
        b->packed = x; b->first = 1;   // the matmuls wait for it
    }
    bind(b, 0, c->buf); bind(b, 1, g->act); bind(b, 2, g->I);
    if (T <= MV_MAX_T && !tensor) {
        MV p = { .n_in = n_in, .n_out = no, .w_off = off, .x_off = x, .x_stride = n_in, .y_off = y, .y_stride = no,
                 .lanes = mv_lanes(n_in), .n_tok = T, .x_div = 1 };
        ARGS(b, 3, p);
        if (T == 1 && q4) run3(b, g->mv1_q4_K, (no + 31) / 32, 1, 1, 256);
        else run3(b, T <= 4 ? g->mv[wt] : g->mv8[wt], (no + 256 / p.lanes - 1) / (256 / p.lanes), 1, 1, 256);
        return;
    }
    MM p = { .n_in = n_in, .n_out = no, .w_off = off, .row_bytes = row_bytes(w->type, n_in), .x_off = x, .x_stride = n_in,
             .y_off = y, .y_stride = no, .T = T, .x_div = 1 };
    ARGS(b, 3, p);
    if (tensor) {
        int nc = T <= 32 && q4 ? 32 : T <= 64 ? 64 : 128;
        kpipe k = q4 ? (nc == 32 ? g->mq32_q4_K : nc == 64 ? g->mq64_q4_K : g->mq128_q4_K) : nc == 64 ? g->mh64[wt] : g->mh128[wt];
        bind(b, 4, g->xh); run3(b, k, (no + 63) / 64, (T + nc - 1) / nc, 1, 128);
    }
    else run3(b, g->mm[wt], (no + 63) / 64, (T + 31) / 32, 1, 128);
}
// y = rms(x) * w (w NONE: no weight), T rows of E
static void rmsn(pass *b, uint32_t x, uint32_t y, uint32_t w, float eps, int T) {
    IRMS p = { .n = b->m->E, .x_off = x, .xs = b->m->E, .y_off = y, .ys = b->m->E, .g_off = w, .eps = eps };
    bind(b, 0, b->g->act); bind(b, 1, b->g->S); ARGS(b, 2, p);
    run(b, b->g->ink_rms, T, 256);
}
// cur += rms(o) * w (the post norm, eps 1e-8 in llama.cpp, and the residual add), then x = rms(cur) * next
static void post_add(pass *b, uint32_t w, uint32_t next) {
    glim *m = b->m;
    GPOST p = { .E = (uint32_t)m->E, .cur_off = m->cur, .o_off = m->o, .x_off = m->x, .post_off = w, .next_off = next, .post_eps = 1e-8f, .next_eps = m->eps };
    bind(b, 0, b->g->act); bind(b, 1, b->g->S); ARGS(b, 2, p);
    run(b, b->g->glim_post, b->T, 256);
}

// ---------------------------------------------------------------- one layer
// x = the normalised input of the layer on entry, of the next one (or of the head) on exit
static void layer_enc(pass *b, int il) {
    glim *m = b->m; gpu *g = b->g; const gl_layer *l = &m->L[il]; const gl_so *so = &m->so[il]; int T = b->T;
    par_begin(b);
    matmul(b, &l->wq, m->x, m->qf); matmul(b, &l->wk, m->x, m->k); matmul(b, &l->wv, m->x, m->v); matmul(b, &l->wg, m->x, m->gt);
    par_end(b);
    stage(b, 0, "qkv_gate");
    // rope only on the sliding-window layers (llama.cpp: rope_pattern = is_swa)
    ATT p = { .D = m->D, .NH = m->H, .NKV = m->KV, .n_rot = l->swa ? m->D : 0, .pos0 = b->pos0, .T = T,
              .qf_off = m->qf, .k_off = m->k, .v_off = m->v, .q_off = m->q, .gate_off = m->gt, .att_off = m->att,
              .qn_off = so->qn, .kn_off = so->kn, .eps = m->eps, .base = m->rope_base, .kpool = 1, .n_split = 1,
              .part_off = g->attp, .q_sep = 1, .rope_norm = 1, .n_swa = l->swa ? m->n_swa : 0 };
    bind(b, 0, g->act); bind(b, 1, g->S); bind(b, 2, m->kc[il]); bind(b, 3, m->vc[il]); ARGS(b, 4, p);
    bind(b, 5, g->xh); bind(b, 6, g->act);   // qh (unused here), mrope positions (unused: rope_norm)
    run(b, g->attn_prep, T * (m->H + m->KV), m->D);
    int G = m->H / m->KV;
    if (T > MV_MAX_T && g->tensor_mm && m->D == 128 && 32 % G == 0) {   // flash attention: 32 / G tokens per threadgroup
        bind(b, 1, m->kc[il]); bind(b, 2, m->vc[il]); ARGS(b, 3, p); bind(b, 4, g->xh); bind(b, 5, g->act);
        run(b, g->fa_d128, (NSUInteger)((T + 32 / G - 1) / (32 / G)) * m->KV, 128);
        goto attended;
    }
    int QT = T >= 4 && 32 * G * 4 <= 1024 ? 4 : 1;
    if (T <= MV_MAX_T) {   // split-K over the keys the last token sees, as metalmoe_metal.m and the kernel compute it
        uint32_t mx = att_split_max < ATT_SPLIT_CAP ? att_split_max : ATT_SPLIT_CAP;
        p.split_keys = att_split_keys; p.split_max = mx;
        p.n_split = att_splits(b->pos0, T, QT, p.n_swa, att_split_keys, mx);
    } else p.split_max = 1;   // one split: all the group's keys
    bind(b, 1, m->kc[il]); bind(b, 2, m->vc[il]); ARGS(b, 3, p); bind(b, 5, g->act);
    run(b, QT == 1 && T <= MV_MAX_T && m->D == 128 ? g->attn1 : g->attn, (NSUInteger)((T + QT - 1) / QT) * m->KV * p.n_split, 32 * G * QT);
    if (p.n_split > 1) run(b, g->attn_merge, T * m->H, m->D);
attended:
    stage(b, 1, "attn");
    matmul(b, &l->wo, m->att, m->o);
    post_add(b, so->post_attn, so->ffn_norm);
    stage(b, 2, "attn_out");
    wchunk *cg = chunk_of(g, &l->gate);
    if (T <= (l->gate.type == 12 && g->tensor_mm ? 1 : 4) && l->gate.type == l->up.type && cg == chunk_of(g, &l->up)) {   // gate, up and SwiGLU in one matvec
        uint32_t n_in = (uint32_t)l->gate.ne0, no = (uint32_t)l->gate.ne1;
        MV q = { .n_in = n_in, .n_out = no, .w_off = (uint64_t)((const uint8_t *)l->gate.d - cg->base), .x_off = m->x,
                 .x_stride = n_in, .y_off = m->fa, .y_stride = no, .lanes = mv_lanes(n_in), .n_tok = T, .x_div = 1,
                 .glu_off = (const uint8_t *)l->up.d - (const uint8_t *)l->gate.d };
        bind(b, 0, cg->buf); bind(b, 1, g->act); bind(b, 2, g->I);
        ARGS(b, 3, q);
        if (T == 1 && l->gate.type == 12) run(b, g->mvg1_q4_K, (no + 31) / 32, 256);
        else run(b, g->mvg[wtype(l->gate.type)], (no + 256 / q.lanes - 1) / (256 / q.lanes), 256);
    } else {
        par_begin(b); matmul(b, &l->gate, m->x, m->fa); matmul(b, &l->up, m->x, m->fb); par_end(b);
        MOE q = { .a_off = m->fa, .b_off = m->fb, .n_ab = (uint32_t)(T * m->FF) };
        bind(b, 0, g->act); ARGS(b, 1, q);
        grid(b, g->swiglu, (NSUInteger)T * m->FF);
    }
    matmul(b, &l->down, m->fa, m->o);
    post_add(b, so->post_ffn, il + 1 < m->n_layer ? m->so[il + 1].attn_norm : m->s_out);
    stage(b, 3, "ffn");
}

static int eval_once(glim *m, const int32_t *tok, int T, int rows) {
    gpu *g = &m->g; float *Ah = g->act.contents;
    size_t erb = row_bytes(m->tok_embd.type, m->E);
    for (int t = 0; t < T; t++) dequant_row(m->tok_embd.type, (const uint8_t *)m->tok_embd.d + (size_t)tok[t] * erb, Ah + m->cur + (size_t)t * m->E, m->E);
    int cells = vit_take(m->vit, tok, T, Ah + m->cur, m->E);
    pass b = { .m = m, .g = g, .T = T, .pos0 = m->n_past };
    b.cb = [g->cq commandBuffer]; b.e = [b.cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    rmsn(&b, m->cur, m->cur, NONE, m->eps, T);   // the embedding's own RMS norm, no weight
    rmsn(&b, m->cur, m->x, m->so[0].attn_norm, m->eps, T);
    for (int il = 0; il < m->n_layer; il++) layer_enc(&b, il);
    b.T = rows;
    matmul(&b, &m->output, m->x + (uint32_t)(T - rows) * m->E, m->lg);
    stage(&b, 4, "head");
    [b.e endEncoding]; [b.cb commit]; [b.cb waitUntilCompleted];
    if (b.cb.status == MTLCommandBufferStatusError) { fprintf(stderr, "muse-glimmer GPU: %s\n", b.cb.error.localizedDescription.UTF8String); vit_untake(m->vit, cells); return -1; }
    prof_n[7] = "gpu"; prof_t[7] += b.cb.GPUEndTime - b.cb.GPUStartTime;   // under METALMOE_PROF: the last stage only
    m->n_past += T;
    return 0;
}

// T tokens at n_past, logits of the last rows of them in lg. The K/V rows are all the state, so a failed command
// buffer (a GPU reset caused by another process, say) is run again, once.
static int eval_block(glim *m, const int32_t *tok, int T, int rows) { return eval_once(m, tok, T, rows) ? eval_once(m, tok, T, rows) : 0; }
static float *logits_row(glim *m, int r) {
    const float *lg = (const float *)m->g.act.contents + m->lg + (size_t)r * m->n_vocab;
    for (int i = 0; i < m->n_vocab; i++) {
        float x = lg[i] * m->logit_scale;
        m->logits[i] = m->softcap > 0 ? m->softcap * tanhf(x / m->softcap) : x;
    }
    return m->logits;
}

float *glim_eval_gpu(glim *m, const int32_t *tok, int n) {
    if (n <= 0 || m->n_past + n > m->n_ctx) return NULL;
    for (int i = 0; i < n; i++) if (tok[i] < 0 || tok[i] >= m->n_vocab) return NULL;
    for (int i = 0; i < n; i += GL_T)
        if (eval_block(m, tok + i, n - i < GL_T ? n - i : GL_T, 1)) return NULL;
    return logits_row(m, 0);
}

// n-gram draft: what followed an earlier occurrence of the last tokens of h[0..n), up to kmax tokens, ending at an end
// token or before an image: of the occurrences of the last NG_MIN tokens the one sharing the longest suffix, the latest on ties.
// A verify block costs ~2 steps (T 2) to 2.5 (T 32), a rejected draft one or more: replayed on real replies, NG_MIN 4 never
// lost to plain decoding (3 lost 2% on prose) and gave the most on copied code; adapting it to the acceptance gave no more
enum { NG_MIN = 4, NG_CAP = 64 };
static int ngram_draft(const glim *m, const int32_t *h, int n, int32_t *d, int kmax) {
    int bj = -1, bl = NG_MIN - 1;
    for (int j = n - 2; j >= NG_MIN - 1 && bl < NG_CAP; j--) {   // h[..j] ends like h[..n - 1]
        if (h[j] != h[n - 1] || h[j - 1] != h[n - 2]) continue;
        int l = 2;
        while (l < NG_CAP && l <= j && h[j - l] == h[n - 1 - l]) l++;
        if (l > bl) bl = l, bj = j;
    }
    int k = 0;
    if (bj >= 0) while (k < kmax && bj + 1 + k < n && h[bj + 1 + k] >= 0 && !(k && tok_is_eog(m->tok, d[k - 1]))) d[k] = h[bj + 1 + k], k++;
    return k;
}

int glim_spec_next(glim *m, const int32_t *h, int n, float temp, float min_p, int top_k, float top_p, uint64_t seed, int32_t *out) {
    int32_t blk[GLIM_SPEC_MAX];
    int P = m->n_past, room = m->n_ctx - P - 1, k = 0;
    if (n != P + 1 || room < 0 || h[P] < 0 || h[P] >= m->n_vocab) return -1;
    blk[0] = h[P];
    if (m->g.tensor_mm && !getenv("METALMOE_NO_NGRAM"))
        k = ngram_draft(m, h, n, blk + 1, room < GLIM_SPEC_MAX - 1 ? room : GLIM_SPEC_MAX - 1);
    if (eval_block(m, blk, k + 1, k + 1)) return -1;
    int a = 0;
    do out[a] = metalmoe_sample(logits_row(m, a), m->n_vocab, temp, min_p, top_k, top_p, seed, P + a + 1); while (a++ < k && out[a - 1] == blk[a]);
    m->n_past = P + a;   // the rows after the last kept token are overwritten by the next block
    return a;
}

// ---------------------------------------------------------------- setup
static uint32_t region(size_t *top, size_t n) { uint32_t o = (uint32_t)*top; *top += (n + 63) & ~(size_t)63; return o; }

glim *glim_load(const char *path, const char *mmproj, int n_ctx) {
    glim *m = calloc(1, sizeof *m);
    if (!m || gguf_open(&m->f, path)) { fprintf(stderr, "cannot open %s\n", path); free(m); return NULL; }
    need(!gguf_find(&m->f, "split.count"), "split GGUF (merge it first)");   // shortcut: one file, as inkling2
    m->n_layer = (int)ku(m, A "block_count"); m->E = (int)ku(m, A "embedding_length"); m->FF = (int)ku(m, A "feed_forward_length");
    m->H = (int)ku(m, A "attention.head_count"); m->KV = (int)ku(m, A "attention.head_count_kv");
    m->D = (int)ku(m, A "attention.key_length"); m->n_swa = (int)ku(m, A "attention.sliding_window");
    m->eps = kf(m, A "attention.layer_norm_rms_epsilon"); m->rope_base = kf(m, A "rope.freq_base");
    m->logit_scale = kf(m, A "logit_scale");
    m->softcap = gguf_find(&m->f, A "final_logit_softcapping") ? kf(m, A "final_logit_softcapping") : 0;
    need(!gguf_find(&m->f, A "rope.freq_base_swa") || kf(m, A "rope.freq_base_swa") == m->rope_base, "a separate SWA rope base");
    need(!gguf_find(&m->f, A "attention.value_length") || (int)ku(m, A "attention.value_length") == m->D, "value_length != key_length");
    const gkv *pat = key(m, A "attention.sliding_window_pattern");
    need(pat->type == GT_ARR && (pat->v.a.et == GT_BOOL || pat->v.a.et == GT_U8 || pat->v.a.et == GT_I8) && pat->v.a.n == (uint64_t)m->n_layer, "sliding_window_pattern");
    int E = m->E, H = m->H, KV = m->KV, D = m->D;
    // kernels: attn_prep D threads (<= 512), attn D % 32 and <= 256, 32 * H / KV threads <= 1024
    need(m->n_layer > 0 && m->n_layer <= GL_MAXL && E % 256 == 0 && E <= 64 * 256 && D % 32 == 0 && D <= 256 && KV > 0 && H % KV == 0 &&
         H / KV <= 32 && m->FF % 256 == 0 && m->n_swa > 0, "hyperparameters");
    m->tok = tok_load(&m->f);
    need(m->tok != NULL, "tokenizer");
    m->n_vocab = tok_n_vocab(m->tok);
    m->tok_embd = get(m, "token_embd.weight", E, m->n_vocab);
    m->output = get(m, "output.weight", E, m->n_vocab);
    m->out_norm = getf(m, -1, "output_norm.weight", E);
    static const char *nn[6] = { "attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight" };
    for (int il = 0; il < m->n_layer; il++) {
        gl_layer *l = &m->L[il];
        l->swa = pat->v.a.p[il] != 0;
        l->wq = getl(m, il, "attn_q.weight", E, H * D); l->wk = getl(m, il, "attn_k.weight", E, KV * D);
        l->wv = getl(m, il, "attn_v.weight", E, KV * D); l->wg = getl(m, il, "attn_gate.weight", E, H * D);
        l->wo = getl(m, il, "attn_output.weight", H * D, E);
        l->gate = getl(m, il, "ffn_gate.weight", E, m->FF); l->up = getl(m, il, "ffn_up.weight", E, m->FF);
        l->down = getl(m, il, "ffn_down.weight", m->FF, E);
        for (int j = 0; j < 6; j++) m->nrm[il][j] = getf(m, il, nn[j], j < 4 ? E : D);
    }
    m->n_ctx = n_ctx;
    m->logits = calloc(m->n_vocab, sizeof(float));
    need(m->logits != NULL, "out of memory");

    gpu *g = &m->g;
    g->dev = MTLCreateSystemDefaultDevice();
    if (!g->dev) return NULL;
    g->cq = [g->dev newCommandQueue];
    if (load_pipelines(g)) return NULL;
    const gtensor **ts = malloc(m->f.n_tensors * sizeof *ts);
    int nt = 0;
    for (uint64_t i = 0; i < m->f.n_tensors; i++) if (m->f.t[i].type != 0) ts[nt++] = &m->f.t[i];   // f32 norms go to S
    map_tensors(g, &m->f, ts, nt);
    free(ts);
    // small f32 weights
    size_t top = 0;
    for (int il = 0; il < m->n_layer; il++) {
        uint32_t *o = &m->so[il].attn_norm;   // gl_so fields in nn[] order
        for (int j = 0; j < 6; j++) o[j] = region(&top, j < 4 ? E : D);
    }
    m->s_out = region(&top, E);
    g->S = [g->dev newBufferWithLength:top * 4 options:MTLResourceStorageModeShared];
    float *S = g->S.contents;
    for (int il = 0; il < m->n_layer; il++) {
        uint32_t *o = &m->so[il].attn_norm;
        for (int j = 0; j < 6; j++) memcpy(S + o[j], m->nrm[il][j], sizeof(float) * (j < 4 ? E : D));
    }
    memcpy(S + m->s_out, m->out_norm, sizeof(float) * E);
    // scratch for GL_T tokens
    size_t Tm = GL_T, QD = (size_t)H * D, KD = (size_t)KV * D;
    top = 0;
    m->cur = region(&top, Tm * E); m->x = region(&top, Tm * E); m->qf = region(&top, Tm * QD); m->k = region(&top, Tm * KD);
    m->v = region(&top, Tm * KD); m->gt = region(&top, Tm * QD); m->q = region(&top, Tm * QD); m->att = region(&top, Tm * QD);
    m->o = region(&top, Tm * E); m->fa = region(&top, Tm * m->FF); m->fb = region(&top, Tm * m->FF);
    m->lg = region(&top, (size_t)GLIM_SPEC_MAX * m->n_vocab);
    g->attp = region(&top, (size_t)MV_MAX_T * H * ATT_SPLIT_CAP * (D + 2));
    g->act = [g->dev newBufferWithLength:top * 4 options:MTLResourceStorageModeShared];
    size_t ti = 0;
    g->i_prow = region(&ti, Tm);
    g->I = [g->dev newBufferWithLength:ti * 4 options:MTLResourceStorageModeShared];
    size_t xin = (size_t)(m->FF > E ? m->FF : E); if (xin < QD) xin = QD;
    g->xh = [g->dev newBufferWithLength:2 * Tm * xin options:MTLResourceStorageModePrivate];
    if (!g->act || !g->I || !g->xh || !g->S) { fprintf(stderr, "muse-glimmer GPU: scratch allocation failed\n"); return NULL; }
    for (int il = 0; il < m->n_layer; il++) {   // half K/V rows [n_ctx][KV * D]; shared: snapshots memcpy them
        m->kc[il] = [g->dev newBufferWithLength:2 * KD * n_ctx options:MTLResourceStorageModeShared];
        m->vc[il] = [g->dev newBufferWithLength:2 * KD * n_ctx options:MTLResourceStorageModeShared];
        if (!m->kc[il] || !m->vc[il]) { fprintf(stderr, "muse-glimmer GPU: K/V cache allocation failed (n_ctx %d)\n", n_ctx); return NULL; }
    }
    if (mmproj && !(m->vit = vit_load(g, mmproj, VIT_GLIMMER, m->tok, E))) return NULL;
    return m;
}
#undef A

void glim_reset(glim *m) { m->n_past = 0; }
const tokenizer *glim_tok(const glim *m) { return m->tok; }
vit *glim_vit(const glim *m) { return m->vit; }
int glim_n_vocab(const glim *m) { return m->n_vocab; }
int glim_n_past(const glim *m) { return m->n_past; }

// ---------------------------------------------------------------- snapshots (server prompt cache)
struct glim_snap { int n, kv; size_t len; uint8_t *d; };
enum { SNAP_MAGIC = 0x324d4c47 };   // "GLM2"
// rows a snapshot at n carries for layer il: a sliding-window layer reads only the last n_swa again
static int snap_rows(const glim *m, int il, int n) { return m->L[il].swa && n > m->n_swa ? m->n_swa : n; }
static size_t snap_len(glim *m, int n, int kv) {
    size_t len = 0;
    for (int il = 0; kv && il < m->n_layer; il++) len += (size_t)2 * 2 * m->KV * m->D * snap_rows(m, il, n);
    return len;
}
static void snap_copy(glim *m, uint8_t *d, int n, int save) {
    for (int il = 0; il < m->n_layer; il++) {
        int rows = snap_rows(m, il, n);
        size_t row = (size_t)2 * m->KV * m->D, rb = row * rows, off = row * (n - rows);   // rows [n - rows, n) of one buffer
        for (int c = 0; c < 2; c++, d += rb) {
            uint8_t *buf = (uint8_t *)(c ? m->vc[il] : m->kc[il]).contents + off;
            if (save) memcpy(d, buf, rb); else memcpy(buf, d, rb);
        }
    }
}
glim_snap *glim_gpu_snap(glim *m, int kv) {
    if (!m->n_past) return NULL;
    glim_snap *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->n = m->n_past; s->kv = kv; s->len = snap_len(m, s->n, kv);
    if (s->len && !(s->d = malloc(s->len))) { free(s); return NULL; }
    if (kv) snap_copy(m, s->d, s->n, 1);
    return s;
}
int glim_gpu_restore(glim *m, const glim_snap *s) {
    if (!s || s->n > m->n_ctx || s->len != snap_len(m, s->n, s->kv)) return -1;
    if (s->kv) snap_copy(m, s->d, s->n, 0);
    m->n_past = s->n;
    return 0;
}
void glim_snap_free(glim_snap *s) { if (s) { free(s->d); free(s); } }
int glim_snap_n(const glim_snap *s) { return s->n; }
int glim_snap_write(const glim_snap *s, FILE *f) {
    uint32_t h[3] = { SNAP_MAGIC, (uint32_t)s->n, (uint32_t)s->kv };
    uint64_t len = s->len;
    return fwrite(h, sizeof h, 1, f) == 1 && fwrite(&len, 8, 1, f) == 1 && fwrite(s->d, 1, s->len, f) == s->len ? 0 : -1;
}
glim_snap *glim_snap_read(glim *m, FILE *f) {
    uint32_t h[3]; uint64_t len;
    if (fread(h, sizeof h, 1, f) != 1 || fread(&len, 8, 1, f) != 1 || h[0] != SNAP_MAGIC || h[2] > 1 ||
        (int)h[1] <= 0 || (int)h[1] > m->n_ctx || len != snap_len(m, h[1], h[2])) return NULL;
    glim_snap *s = calloc(1, sizeof *s);
    if (!s || (len && !(s->d = malloc(len))) || fread(s->d, 1, len, f) != len) { if (s) free(s->d); free(s); return NULL; }
    s->n = h[1]; s->kv = h[2]; s->len = len;
    return s;
}
