// Inkling 2 (inkling2_loop) forward pass on the CPU, one token at a time, f32 activations, weights read from mmap.
// Reference: llama.cpp src/models/inkling2.cpp, inkling2-loop.cpp; llama-graph.cpp build_moe_ffn and build_attn_mha.
//
// No RoPE: each head adds a learned bias per relative distance (rank-16 table times a per-query vector), and a sink
// logit per query. Short causal convolutions (kernel 4) follow K, V, the attention output and the MoE output; on the
// full-attention layers K and V also get input-dependent taps per head. Every 6 layers a new residual stream starts:
// each block input is mixed from the earlier stream starts by attention over depth. Layers [loop_start, loop_end) run
// loop_count times; every pass after the first restarts from the prelude output, with its own K/V and conv state per
// cache slot, and gated messages mixed from the previous pass enter the Q, K, V and FFN inputs.
#include "inkling2.h"
#include "gguf.h"
#include "quant.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_PHYS 64
#define MAX_SLOT 128
#define MAX_BLOCKS 32

typedef struct { const void *d; uint32_t type; int64_t ne0, ne1, ne2; } W;

typedef struct {
    int swa;
    W wq, wk, wv, wo, gate, q_clip, sink, rel, rel_bias, rel_clip, k_conv, v_conv, post_conv, ffn_post_conv;
    W attn_norm, q_norm, k_norm, v_norm, k_conv_proj, v_conv_proj;   // SWA: attn_norm; full: the others
    W attn_res_query, ffn_res_query, ffn_norm, gate_inp, probs_b, gate_up, gate_up_s, down, down_s;
    W msg_query, ctrl_down[4], ctrl_gain[4], ctrl_forget[4];         // loop core only
} layer;

struct ink2 {
    gguf g;
    tokenizer *tok;
    int n_phys, E, n_head, n_kv, D, n_rel, rel_extent, n_swa, conv_k, block, n_expert, n_used, n_ff, n_vocab, n_vocab_pad;
    int loop_start, loop_end, n_pass, rank, n_slot;
    float eps, qk_clip, rel_clip_t, log_alpha, log_floor, w_scale, situ_b, situ_lb, softcap;
    W tok_embd, tok_norm, output, output_norm, output_res_query;
    layer L[MAX_PHYS];
    float *abl[MAX_PHYS], abl_s[MAX_PHYS]; int abl_k;   // METALMOE_ABLATE: basis [E][abl_k] and strength per layer
    // state
    int n_ctx, n_past;
    float **kc, **vc;   // per cache slot [n_ctx][n_kv * D], after the convolution, clip and norm
    float **conv;       // per cache slot: the last conv_k - 1 inputs of K, V, attention output, FFN output
    float *logits;
};

static void need(int ok, const char *what) { if (!ok) { fprintf(stderr, "bad inkling2 model: %s\n", what); exit(1); } }
static float *falloc(size_t n) { float *p = calloc(n, sizeof(float)); need(p != NULL, "out of memory"); return p; }

#define A "inkling2_loop."
static const gkv *key(ink2 *m, const char *k) { const gkv *v = gguf_find(&m->g, k); need(v != NULL, k); return v; }
static uint64_t ku(ink2 *m, const char *k) { const gkv *v = key(m, k); need(v->type != GT_ARR && v->type != GT_STR, k); return v->type == GT_F32 || v->type == GT_F64 ? (uint64_t)v->v.f : v->v.u; }
static float kf(ink2 *m, const char *k) { const gkv *v = key(m, k); need(v->type == GT_F32 || v->type == GT_F64, k); return (float)v->v.f; }
// element i of an integer or bool array key, or the scalar itself
static int64_t karr(ink2 *m, const char *k, int i) {
    const gkv *v = key(m, k);
    if (v->type != GT_ARR) return (int64_t)v->v.u;
    need((uint64_t)i < v->v.a.n, k);
    switch (v->v.a.et) {
    case GT_BOOL: case GT_U8: case GT_I8: return v->v.a.p[i];
    case GT_U32: { uint32_t x; memcpy(&x, v->v.a.p + 4 * i, 4); return x; }
    case GT_I32: { int32_t x; memcpy(&x, v->v.a.p + 4 * i, 4); return x; }
    }
    need(0, k); return 0;
}

static W get(ink2 *m, const char *name, int64_t ne0, int64_t ne1, int64_t ne2) {
    const gtensor *t = gguf_tensor(&m->g, name);
    if (!t) { fprintf(stderr, "bad inkling2 model: missing tensor %s\n", name); exit(1); }
    if ((int64_t)t->ne[0] != ne0 || (int64_t)t->ne[1] != ne1 || (int64_t)t->ne[2] != ne2 || t->ne[3] != 1) {
        fprintf(stderr, "bad inkling2 model: %s is [%llu,%llu,%llu], expected [%lld,%lld,%lld]\n", name,
                (unsigned long long)t->ne[0], (unsigned long long)t->ne[1], (unsigned long long)t->ne[2],
                (long long)ne0, (long long)ne1, (long long)ne2);
        exit(1);
    }
    need(row_bytes(t->type, ne0) > 0, "weight type (f32, f16, bf16, q8_0, q2_K-q6_K, iq4_nl, nvfp4)");
    return (W){ t->data, t->type, ne0, ne1, ne2 };
}
static W getl(ink2 *m, int il, const char *suffix, int64_t ne0, int64_t ne1, int64_t ne2) {
    char n[128]; snprintf(n, sizeof n, "blk.%d.%s", il, suffix); return get(m, n, ne0, ne1, ne2);
}
static int has(ink2 *m, int il, const char *suffix) {
    char n[128]; snprintf(n, sizeof n, "blk.%d.%s", il, suffix); return gguf_tensor(&m->g, n) != NULL;
}

// METALMOE_ABLATE=edit.safetensors (tools/ink2_edit.py): W' = W - s B Bᵀ W on attention output projections,
// applied to their outputs (before the post-attention convolution, which is per channel): y -= s B (Bᵀ y).
// Keys layers.<il>.attn_output.B (F32 [E, k <= 8]) and layers.<il>.attn_output.s (F32 [1]); any other key is refused.
static const uint8_t *st_find(const char *h, const uint8_t *d, uint64_t dn, int il, const char *suf, uint64_t *nb) {
    char key[96]; snprintf(key, sizeof key, "\"layers.%d.attn_output.%s\"", il, suf);
    const char *k = strstr(h, key);
    if (!k) return NULL;
    const char *end = strchr(k, '}'), *o = strstr(k, "\"data_offsets\""), *t = strstr(k, "\"dtype\"");
    char dt[8] = ""; unsigned long long a = 0, b = 0;
    need(end && o && t && o < end && t < end && sscanf(t + 7, " : \"%7[^\"]\"", dt) == 1 && !strcmp(dt, "F32") &&
         sscanf(o + 14, " : [ %llu , %llu ]", &a, &b) == 2 && a <= b && b <= dn, "METALMOE_ABLATE: tensor entry");
    *nb = b - a;
    return d + a;
}
static void load_ablate(ink2 *m) {
    const char *path = getenv("METALMOE_ABLATE");
    if (!path || !*path) return;
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc(n > 0 ? n : 1);
    need(n >= 8 && buf && fread(buf, 1, n, f) == (size_t)n, "METALMOE_ABLATE: read");
    fclose(f);
    uint64_t hn; memcpy(&hn, buf, 8);
    need(hn <= (uint64_t)n - 8, "METALMOE_ABLATE: header size");
    char *h = strndup((const char *)buf + 8, hn);
    const uint8_t *d = buf + 8 + hn; uint64_t dn = n - 8 - hn, E = m->E;
    int found = 0, total = 0;
    for (const char *p = h; (p = strstr(p, "\"data_offsets\"")); p++) total++;
    for (int il = 0; il < m->n_phys; il++) {
        uint64_t nb, ns;
        const uint8_t *B = st_find(h, d, dn, il, "B", &nb), *sp = st_find(h, d, dn, il, "s", &ns);
        if (!B && !sp) continue;
        need(B && sp && ns == 4 && nb % (4 * E) == 0 && nb / (4 * E) >= 1 && nb / (4 * E) <= 8 &&
             (!m->abl_k || (uint64_t)m->abl_k == nb / (4 * E)), "METALMOE_ABLATE: B [E, k<=8] with one k, s [1]");
        m->abl_k = nb / (4 * E);
        m->abl[il] = falloc(nb / 4); memcpy(m->abl[il], B, nb); memcpy(&m->abl_s[il], sp, 4);
        found += 2;
    }
    need(found > 0 && found == total, "METALMOE_ABLATE: keys other than layers.<il>.attn_output.B / .s (a Qwen4 edit?)");
    fprintf(stderr, "METALMOE_ABLATE: %d attention outputs edited, rank %d\n", found / 2, m->abl_k);
    free(h); free(buf);
}

ink2 *ink2_load(const char *path, int n_ctx) {
    ink2 *m = calloc(1, sizeof *m);
    if (!m || gguf_open(&m->g, path)) { fprintf(stderr, "cannot open %s\n", path); free(m); return NULL; }
    const gkv *arch = gguf_find(&m->g, "general.architecture");
    if (!arch || arch->type != GT_STR || arch->v.s.n != 13 || memcmp(arch->v.s.s, "inkling2_loop", 13)) {
        fprintf(stderr, "%s: not an inkling2_loop model\n", path); return NULL;
    }
    // shortcut: one GGUF file; split models need the shard loop of metalmoe_load
    need(!gguf_find(&m->g, "split.count"), "split GGUF (merge it first)");
    m->n_phys = ku(m, A "block_count"); m->E = ku(m, A "embedding_length");
    m->n_head = karr(m, A "attention.head_count", 0); m->n_kv = karr(m, A "attention.head_count_kv", 0);
    m->D = ku(m, A "attention.key_length");
    m->n_rel = ku(m, A "attention.relative_length"); m->rel_extent = ku(m, A "attention.relative_extent");
    m->n_swa = ku(m, A "attention.sliding_window"); m->conv_k = ku(m, A "shortconv.l_cache");
    m->block = ku(m, A "attn_res.block_size");
    m->n_expert = ku(m, A "expert_count"); m->n_used = ku(m, A "expert_used_count");
    m->n_ff = karr(m, A "expert_feed_forward_length", 0);
    m->n_vocab_pad = ku(m, A "vocab_size"); m->n_vocab = ku(m, A "vocab_size_unpadded");
    m->loop_start = ku(m, A "loop.start"); m->loop_end = ku(m, A "loop.end"); m->n_pass = ku(m, A "loop.count");
    m->rank = ku(m, A "loop.gate_rank");
    m->eps = kf(m, A "attention.layer_norm_rms_epsilon"); m->qk_clip = kf(m, A "attention.qk_clip");
    m->rel_clip_t = kf(m, A "attention.relative_clip");
    m->log_alpha = kf(m, A "attention.log_scale_alpha"); m->log_floor = ku(m, A "attention.log_scale_floor");
    m->situ_b = kf(m, A "activation.situ_beta"); m->situ_lb = kf(m, A "activation.situ_linear_beta");
    m->w_scale = gguf_find(&m->g, A "expert_weights_scale") ? kf(m, A "expert_weights_scale") : 1.0f;
    m->softcap = gguf_find(&m->g, A "final_logit_softcapping") ? kf(m, A "final_logit_softcapping") : 0.0f;
    const gkv *var = gguf_find(&m->g, A "loop.varying");
    need(!var || !var->v.u, "loop.varying (variable loops are not supported)");
    int E = m->E, D = m->D, H = m->n_head, KV = m->n_kv, R = m->n_rel, K = m->conv_k;
    need(m->n_phys > 0 && m->n_phys <= MAX_PHYS && E > 0 && E % 64 == 0 && D > 0 && D <= 256 && KV > 0 && H % KV == 0 &&
         R > 0 && R <= 64 && m->rel_extent > 0 && m->n_swa > 0 && K >= 2 && K <= 8 && m->block > 0 &&
         m->n_expert > 0 && m->n_expert <= 512 && m->n_used > 0 && m->n_used <= m->n_expert && m->n_used <= 64 &&
         m->n_ff > 0 && m->n_vocab > 0 && m->n_vocab <= m->n_vocab_pad, "hyperparameters");
    need(m->n_pass >= 2 && m->rank > 0 && m->loop_start > 0 && m->loop_start < m->loop_end && m->loop_end <= m->n_phys &&
         m->loop_start % m->block == 0 && m->loop_end % m->block == 0, "loop core");
    m->n_slot = m->n_phys + (m->n_pass - 1) * (m->loop_end - m->loop_start);
    need(m->n_slot <= MAX_SLOT && (m->n_phys + m->n_pass * (m->loop_end - m->loop_start)) / m->block < MAX_BLOCKS, "cache slots");
    for (int il = 0; il < m->n_phys; il++)
        need(karr(m, A "attention.head_count", il) == H && karr(m, A "attention.head_count_kv", il) == KV &&
             karr(m, A "expert_feed_forward_length", il) == m->n_ff, "per-layer head counts / FFN sizes must be equal");

    m->tok = tok_load(&m->g);
    need(m->tok != NULL && tok_n_vocab(m->tok) == m->n_vocab, "tokenizer (its size must equal vocab_size_unpadded)");
    m->tok_embd = get(m, "token_embd.weight", E, m->n_vocab_pad, 1);
    m->tok_norm = get(m, "token_embd_norm.weight", E, 1, 1);
    m->output = get(m, "output.weight", E, m->n_vocab_pad, 1);
    m->output_norm = get(m, "output_norm.weight", E, 1, 1);
    m->output_res_query = get(m, "output_res_query.weight", E, 1, 1);
    int QD = H * D, KD = KV * D, FF = m->n_ff, NE = m->n_expert;
    for (int il = 0; il < m->n_phys; il++) {
        layer *l = &m->L[il];
        l->swa = karr(m, A "attention.sliding_window_pattern", il) != 0;
        int ext = l->swa ? m->n_swa : m->rel_extent;
        l->wq = getl(m, il, "attn_q.weight", E, QD, 1); l->wk = getl(m, il, "attn_k.weight", E, KD, 1);
        l->wv = getl(m, il, "attn_v.weight", E, KD, 1); l->wo = getl(m, il, "attn_output.weight", QD, E, 1);
        l->gate = getl(m, il, "attn_gate.weight", E, QD, 1);
        l->q_clip = getl(m, il, "attn_q_clip.weight", D, H, 1); l->sink = getl(m, il, "attn_sink_proj.weight", E, H, 1);
        l->rel = getl(m, il, "attn_rel.weight", E, R * H, 1); l->rel_bias = getl(m, il, "attn_rel_bias.weight", R, ext, 1);
        l->rel_clip = getl(m, il, "attn_rel_clip.weight", R, H, 1);
        l->k_conv = getl(m, il, "attn_k_conv.weight", K, KD, 1); l->v_conv = getl(m, il, "attn_v_conv.weight", K, KD, 1);
        l->post_conv = getl(m, il, "attn_post_conv.weight", K, E, 1);
        l->ffn_post_conv = getl(m, il, "ffn_post_conv.weight", K, E, 1);
        if (l->swa) l->attn_norm = getl(m, il, "attn_norm.weight", E, 1, 1);
        else {
            l->q_norm = getl(m, il, "attn_q_inp_norm.weight", E, 1, 1); l->k_norm = getl(m, il, "attn_k_inp_norm.weight", E, 1, 1);
            l->v_norm = getl(m, il, "attn_v_inp_norm.weight", E, 1, 1);
            l->k_conv_proj = getl(m, il, "attn_k_conv_proj.weight", E, K * KV, 1);
            l->v_conv_proj = getl(m, il, "attn_v_conv_proj.weight", E, K * KV, 1);
        }
        if (il > 0) l->attn_res_query = getl(m, il, "attn_res_query.weight", E, l->swa ? 1 : 3, 1);
        l->ffn_res_query = getl(m, il, "ffn_res_query.weight", E, 1, 1);
        l->ffn_norm = getl(m, il, "ffn_norm.weight", E, 1, 1);
        l->gate_inp = getl(m, il, "ffn_gate_inp.weight", E, NE, 1);
        if (has(m, il, "exp_probs_b.bias")) l->probs_b = getl(m, il, "exp_probs_b.bias", NE, 1, 1);
        l->gate_up = getl(m, il, "ffn_gate_up_exps.weight", E, 2 * FF, NE);
        l->down = getl(m, il, "ffn_down_exps.weight", FF, E, NE);
        if (has(m, il, "ffn_gate_up_exps.scale")) l->gate_up_s = getl(m, il, "ffn_gate_up_exps.scale", NE, 1, 1);
        if (has(m, il, "ffn_down_exps.scale")) l->down_s = getl(m, il, "ffn_down_exps.scale", NE, 1, 1);
        if (il >= m->loop_start && il < m->loop_end) {
            static const char *cn[4] = { "q", "k", "v", "ffn" };
            l->msg_query = getl(m, il, "loop_msg_query.weight", E, 4, 1);
            for (int c = 0; c < 4; c++) {
                char s[64];
                snprintf(s, sizeof s, "loop_%s_ctrl_down.weight", cn[c]); l->ctrl_down[c] = getl(m, il, s, 2 * E, m->rank, 1);
                snprintf(s, sizeof s, "loop_%s_ctrl_gain.weight", cn[c]); l->ctrl_gain[c] = getl(m, il, s, m->rank, E, 1);
                snprintf(s, sizeof s, "loop_%s_ctrl_forget.weight", cn[c]); l->ctrl_forget[c] = getl(m, il, s, m->rank, E, 1);
            }
        }
    }
    load_ablate(m);
    need(n_ctx > 0, "n_ctx");
    m->n_ctx = n_ctx;
    m->kc = calloc(m->n_slot, sizeof(float *)); m->vc = calloc(m->n_slot, sizeof(float *)); m->conv = calloc(m->n_slot, sizeof(float *));
    for (int s = 0; s < m->n_slot; s++) {
        // shortcut: f32 K/V for every position, SWA layers included (n_ctx * 8 KB per slot); this is the reference path
        m->kc[s] = falloc((size_t)n_ctx * KD); m->vc[s] = falloc((size_t)n_ctx * KD);
        m->conv[s] = falloc((size_t)(K - 1) * (2 * KD + 2 * E));
    }
    m->logits = falloc(m->n_vocab_pad);
    return m;
}
#undef A

void ink2_reset(ink2 *m) {
    for (int s = 0; s < m->n_slot; s++) memset(m->conv[s], 0, sizeof(float) * (m->conv_k - 1) * (2 * m->n_kv * m->D + 2 * m->E));
    m->n_past = 0;
}
const tokenizer *ink2_tok(const ink2 *m) { return m->tok; }
int ink2_n_vocab(const ink2 *m) { return m->n_vocab; }
int ink2_n_past(const ink2 *m) { return m->n_past; }

// ---------------------------------------------------------------- math
static float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
static void mv(const W *w, const float *x, float *y) { matvec(w->type, w->d, x, y, w->ne0, w->ne1); }
static void vec(const W *w, float *y, int64_t n) { dequant_row(w->type, w->d, y, n); }
static void rms(float *y, const float *x, const float *g, int n, float eps) {
    double ss = 0; for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float k = 1.0f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * k * (g ? g[i] : 1.0f);
}
static void rms_w(ink2 *m, const W *g, float *y, const float *x) {
    float *gw = falloc(m->E); vec(g, gw, m->E); rms(y, x, gw, m->E, m->eps); free(gw);
}
// x * min(1, t / |x|) after the optional per-channel scale
static void clip(float *x, const float *scale, int n, float t) {
    if (scale) for (int i = 0; i < n; i++) x[i] *= scale[i];
    double ss = 0; for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float nrm = sqrtf((float)ss), k = t / (nrm > t ? nrm : t);
    for (int i = 0; i < n; i++) x[i] *= k;
}

// attention over depth: query j of q [nq][E] mixes norm(blocks[0..nb)) and norm(cur) by softmax(scores / sqrt(E)) into out[j]
static void mix(ink2 *m, float *const *blocks, int nb, const float *cur, const W *q, int nq, float *out) {
    int E = m->E, ns = nb + 1;
    float *st = falloc((size_t)ns * E), *qw = falloc((size_t)nq * E), *sc = falloc(ns);
    for (int s = 0; s < nb; s++) rms(st + (size_t)s * E, blocks[s], NULL, E, 1e-6f);
    rms(st + (size_t)nb * E, cur, NULL, E, 1e-6f);
    vec(q, qw, (int64_t)nq * E);
    for (int j = 0; j < nq; j++) {
        float mx = -INFINITY, sum = 0;
        for (int s = 0; s < ns; s++) {
            double d = 0; for (int i = 0; i < E; i++) d += (double)st[(size_t)s * E + i] * qw[(size_t)j * E + i];
            sc[s] = (float)d / sqrtf((float)E); if (sc[s] > mx) mx = sc[s];
        }
        for (int s = 0; s < ns; s++) { sc[s] = expf(sc[s] - mx); sum += sc[s]; }
        float *o = out + (size_t)j * E;
        for (int i = 0; i < E; i++) o[i] = 0;
        for (int s = 0; s < ns; s++) { float p = sc[s] / sum; for (int i = 0; i < E; i++) o[i] += p * st[(size_t)s * E + i]; }
    }
    free(st); free(qw); free(sc);
}

// causal short convolution with a residual over channels [C], history hist [(K-1)][C] (oldest first);
// dyn [heads][K]: input-dependent taps per head (lag 0 = this token)
static void convolve(ink2 *m, float *x, const W *w, const float *dyn, int heads, float *hist, int C) {
    int K = m->conv_k;
    float *wt = falloc((size_t)K * C), *out = falloc(C);
    vec(w, wt, (int64_t)K * C);
    for (int c = 0; c < C; c++) {
        float s = 0;
        for (int k = 0; k < K - 1; k++) s += hist[(size_t)k * C + c] * wt[(size_t)c * K + k];
        s += x[c] * wt[(size_t)c * K + K - 1];
        if (dyn) {
            int h = c / (C / heads);
            for (int lag = 0; lag < K; lag++) s += (lag ? hist[(size_t)(K - 1 - lag) * C + c] : x[c]) * dyn[h * K + lag];
        }
        out[c] = s;
    }
    memmove(hist, hist + C, sizeof(float) * (size_t)(K - 2) * C);
    memcpy(hist + (size_t)(K - 2) * C, x, sizeof(float) * C);
    float k = 1.0f / sqrtf((float)((dyn ? 2 : 1) * K + 1));
    for (int c = 0; c < C; c++) x[c] = (x[c] + out[c]) * k;
    free(wt); free(out);
}

// (1 - forget) * x + gain * msg, both gated on [norm(x); norm(msg)] through a rank-r bottleneck
static void control(ink2 *m, const layer *l, int c, float *x, const float *msg) {
    int E = m->E;
    float *g = falloc(2 * (size_t)E), *z = falloc(m->rank), *gain = falloc(E), *fg = falloc(E);
    rms(g, x, NULL, E, 1e-6f); rms(g + E, msg, NULL, E, 1e-6f);
    mv(&l->ctrl_down[c], g, z);
    mv(&l->ctrl_gain[c], z, gain); mv(&l->ctrl_forget[c], z, fg);
    for (int i = 0; i < E; i++) x[i] = x[i] - tanhf(fg[i]) * x[i] + tanhf(gain[i]) * msg[i];
    free(g); free(z); free(gain); free(fg);
}

static void moe(ink2 *m, const layer *l, const float *x, float *out) {
    int E = m->E, NE = m->n_expert, FF = m->n_ff, K = m->n_used;
    float *lg = falloc(NE), *sel = falloc(NE), *gu = falloc(2 * (size_t)FF), *h = falloc(FF), *y = falloc(E);
    float *bias = falloc(NE), *s_gu = falloc(NE), *s_dn = falloc(NE);
    mv(&l->gate_inp, x, lg);
    if (l->probs_b.d) vec(&l->probs_b, bias, NE);
    for (int e = 0; e < NE; e++) { s_gu[e] = s_dn[e] = 1.0f; }
    if (l->gate_up_s.d) vec(&l->gate_up_s, s_gu, NE);
    if (l->down_s.d) vec(&l->down_s, s_dn, NE);
    for (int e = 0; e < NE; e++) { lg[e] = sigm(lg[e]); sel[e] = lg[e] + bias[e]; }
    int ids[64]; float w[64], wsum = 0;
    for (int k = 0; k < K; k++) {
        int best = -1;
        for (int e = 0; e < NE; e++) {
            int used = 0; for (int j = 0; j < k; j++) used |= ids[j] == e;
            if (!used && (best < 0 || sel[e] > sel[best])) best = e;
        }
        ids[k] = best; w[k] = lg[best]; wsum += w[k];
    }
    memset(out, 0, sizeof(float) * E);
    size_t gu_bytes = row_bytes(l->gate_up.type, E) * 2 * FF, d_bytes = row_bytes(l->down.type, FF) * E;
    for (int k = 0; k < K; k++) {
        int e = ids[k];
        matvec(l->gate_up.type, (const uint8_t *)l->gate_up.d + e * gu_bytes, x, gu, E, 2 * FF);
        for (int i = 0; i < FF; i++) {   // situ(g, u) = b tanh(g / b) sigmoid(g) * lb tanh(u / lb)
            float g = gu[i] * s_gu[e], u = gu[FF + i] * s_gu[e];
            h[i] = m->situ_b * tanhf(g / m->situ_b) * sigm(g) * (m->situ_lb > 0 ? m->situ_lb * tanhf(u / m->situ_lb) : u);
        }
        matvec(l->down.type, (const uint8_t *)l->down.d + e * d_bytes, h, y, FF, E);
        float we = w[k] / (wsum + 1e-20f) * m->w_scale * s_dn[e];
        for (int i = 0; i < E; i++) out[i] += we * y[i];
    }
    free(lg); free(sel); free(gu); free(h); free(y); free(bias); free(s_gu); free(s_dn);
}

// one layer visit: physical layer il at depth position ip, cache slot s; msgs [4][E] on loop passes after the first
static void layer_fwd(ink2 *m, int il, int ip, int s, float *cur, float **blocks, int *nb, const float *msgs) {
    const layer *l = &m->L[il];
    int E = m->E, D = m->D, H = m->n_head, KV = m->n_kv, R = m->n_rel, K = m->conv_k, QD = H * D, KD = KV * D;
    int pos = m->n_past, ext = l->swa ? m->n_swa : m->rel_extent;
    float *inp = falloc(3 * (size_t)E), *x[3] = { inp, inp + E, inp + 2 * E };
    float *sa = falloc(E);
    memcpy(sa, cur, sizeof(float) * E);
    for (int j = 0; j < 3; j++) memcpy(x[j], cur, sizeof(float) * E);
    if (l->attn_res_query.d) {
        int nq = l->swa ? 1 : 3;
        float *mixed = falloc((size_t)nq * E);
        mix(m, blocks, *nb, cur, &l->attn_res_query, nq, mixed);
        for (int j = 0; j < 3; j++) memcpy(x[j], mixed + (size_t)(l->swa ? 0 : j) * E, sizeof(float) * E);
        free(mixed);
    }
    if (msgs) for (int j = 0; j < 3; j++) control(m, l, j, x[j], msgs + (size_t)j * E);
    if (l->swa) for (int j = 0; j < 3; j++) rms_w(m, &l->attn_norm, x[j], x[j]);
    else { rms_w(m, &l->q_norm, x[0], x[0]); rms_w(m, &l->k_norm, x[1], x[1]); rms_w(m, &l->v_norm, x[2], x[2]); }

    float *q = falloc(QD), *k = falloc(KD), *v = falloc(KD), *r = falloc((size_t)R * H), *sink = falloc(H), *gt = falloc(QD);
    float *dk = NULL, *dv = NULL, *hist = m->conv[s];
    mv(&l->wq, x[0], q); mv(&l->wk, x[1], k); mv(&l->wv, x[2], v); mv(&l->rel, x[0], r); mv(&l->sink, x[0], sink);
    mv(&l->gate, x[0], gt);
    if (!l->swa) { dk = falloc((size_t)K * KV); dv = falloc((size_t)K * KV); mv(&l->k_conv_proj, x[1], dk); mv(&l->v_conv_proj, x[2], dv); }
    convolve(m, k, &l->k_conv, dk, KV, hist, KD);
    convolve(m, v, &l->v_conv, dv, KV, hist + (size_t)(K - 1) * KD, KD);
    float *qc = falloc((size_t)D * H), *rc = falloc((size_t)R * H);
    vec(&l->q_clip, qc, (int64_t)D * H); vec(&l->rel_clip, rc, (int64_t)R * H);
    float tau = l->swa ? 1.0f : 1.0f + m->log_alpha * logf(fmaxf(1.0f, (pos + 1.0f) / m->log_floor));
    for (int h = 0; h < H; h++) {
        clip(q + h * D, qc + h * D, D, m->qk_clip); clip(r + h * R, rc + h * R, R, m->rel_clip_t);
        for (int i = 0; i < D; i++) q[h * D + i] *= tau;
        for (int i = 0; i < R; i++) r[h * R + i] *= tau;
    }
    for (int h = 0; h < KV; h++) { clip(k + h * D, NULL, D, m->qk_clip); rms(v + h * D, v + h * D, NULL, D, m->eps); }
    memcpy(m->kc[s] + (size_t)pos * KD, k, sizeof(float) * KD);
    memcpy(m->vc[s] + (size_t)pos * KD, v, sizeof(float) * KD);

    // bias[h][d] = rel_bias[d] . r[h] for distances d < ext, 0 past it; minus the sink logit (the sink itself is 0)
    float *rb = falloc((size_t)R * ext), *bias = falloc((size_t)H * (ext + 1)), *att = falloc(QD);
    vec(&l->rel_bias, rb, (int64_t)R * ext);
    for (int h = 0; h < H; h++) {
        for (int d = 0; d < ext; d++) {
            float b = 0; for (int i = 0; i < R; i++) b += rb[(size_t)d * R + i] * r[h * R + i];
            bias[(size_t)h * (ext + 1) + d] = b - sink[h];
        }
        bias[(size_t)h * (ext + 1) + ext] = -sink[h];
    }
    int p0 = l->swa && pos + 1 > m->n_swa ? pos + 1 - m->n_swa : 0, n = pos + 1 - p0;
    float *sc = falloc(n), scale = 1.0f / sqrtf((float)D);
    for (int h = 0; h < H; h++) {
        int g = h / (H / KV);
        const float *qh = q + h * D;
        float mx = 0;   // the sink logit
        for (int j = 0; j < n; j++) {
            int p = p0 + j, dist = pos - p;
            const float *kp = m->kc[s] + (size_t)p * KD + g * D;
            float d = 0; for (int i = 0; i < D; i++) d += qh[i] * kp[i];
            sc[j] = d * scale + bias[(size_t)h * (ext + 1) + (dist < ext ? dist : ext)];
            if (sc[j] > mx) mx = sc[j];
        }
        float sum = expf(-mx);
        for (int j = 0; j < n; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
        float *o = att + h * D;
        for (int j = 0; j < n; j++) {
            const float *vp = m->vc[s] + (size_t)(p0 + j) * KD + g * D; float p = sc[j] / sum;
            for (int i = 0; i < D; i++) o[i] += p * vp[i];
        }
    }
    for (int i = 0; i < QD; i++) att[i] *= sigm(gt[i]);
    float *a = falloc(E);
    mv(&l->wo, att, a);
    if (m->abl[il]) {   // y -= s B (Bᵀ y)
        const float *B = m->abl[il]; int k = m->abl_k; float c[8] = {0};
        for (int i = 0; i < E; i++) for (int j = 0; j < k; j++) c[j] += B[i * k + j] * a[i];
        for (int i = 0; i < E; i++) for (int j = 0; j < k; j++) a[i] -= m->abl_s[il] * c[j] * B[i * k + j];
    }
    convolve(m, a, &l->post_conv, NULL, 1, hist + (size_t)(K - 1) * 2 * KD, E);
    if (ip % m->block == 0) { blocks[(*nb)++] = sa; memcpy(cur, a, sizeof(float) * E); sa = NULL; }
    else for (int i = 0; i < E; i++) cur[i] = sa[i] + a[i];

    float *f = falloc(E), *y = falloc(E);
    mix(m, blocks, *nb, cur, &l->ffn_res_query, 1, f);
    if (msgs) control(m, l, 3, f, msgs + 3 * (size_t)E);
    rms_w(m, &l->ffn_norm, f, f);
    moe(m, l, f, y);
    convolve(m, y, &l->ffn_post_conv, NULL, 1, hist + (size_t)(K - 1) * (2 * KD + E), E);
    for (int i = 0; i < E; i++) cur[i] += y[i];

    free(inp); free(sa); free(q); free(k); free(v); free(r); free(sink); free(gt); free(dk); free(dv); free(qc); free(rc);
    free(rb); free(bias); free(att); free(sc); free(a); free(f); free(y);
}

float *ink2_step(ink2 *m, int32_t token) {
    if (m->n_past >= m->n_ctx || token < 0 || token >= m->n_vocab) return NULL;
    int E = m->E, S = m->loop_start, End = m->loop_end, nb = 0, nbank = 0;
    float *cur = falloc(E), *blocks[MAX_BLOCKS], *bank[MAX_BLOCKS];
    dequant_row(m->tok_embd.type, (const uint8_t *)m->tok_embd.d + (size_t)token * row_bytes(m->tok_embd.type, E), cur, E);
    rms_w(m, &m->tok_norm, cur, cur);
    for (int il = 0; il < S; il++) layer_fwd(m, il, il, il, cur, blocks, &nb, NULL);
    int n_pre = nb;
    float *prelude = falloc(E), *bank_out = falloc(E), *msgs = falloc(4 * (size_t)E);
    memcpy(prelude, cur, sizeof(float) * E);
    for (int pass = 0; pass < m->n_pass; pass++) {
        if (pass > 0) {   // the bank: the previous pass's blocks after its first core block, and its output
            for (int i = 0; i < nbank; i++) free(bank[i]);
            nbank = 0;
            free(blocks[n_pre]);
            for (int i = n_pre + 1; i < nb; i++) bank[nbank++] = blocks[i];
            nb = n_pre;
            memcpy(bank_out, cur, sizeof(float) * E);
            memcpy(cur, prelude, sizeof(float) * E);
        }
        for (int ip = S; ip < End; ip++) {
            int slot = pass == 0 ? ip : m->n_phys + (pass - 1) * (End - S) + (ip - S);
            if (pass > 0) mix(m, bank, nbank, bank_out, &m->L[ip].msg_query, 4, msgs);
            layer_fwd(m, ip, ip, slot, cur, blocks, &nb, pass > 0 ? msgs : NULL);
        }
    }
    for (int il = End; il < m->n_phys; il++) layer_fwd(m, il, il, il, cur, blocks, &nb, NULL);
    float *o = falloc(E);
    mix(m, blocks, nb, cur, &m->output_res_query, 1, o);
    rms_w(m, &m->output_norm, o, o);
    mv(&m->output, o, m->logits);
    if (m->softcap > 0) for (int i = 0; i < m->n_vocab; i++) m->logits[i] = m->softcap * tanhf(m->logits[i] / m->softcap);
    for (int i = 0; i < nb; i++) free(blocks[i]);
    for (int i = 0; i < nbank; i++) free(bank[i]);
    free(cur); free(prelude); free(bank_out); free(msgs); free(o);
    m->n_past++;
    return m->logits;
}
