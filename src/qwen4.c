// Qwen4-35B-A3B forward pass, one token at a time, float32 activations, weights read from mmap.
// Reference: llama.cpp src/models/qwen4exp.cpp (graph), ggml-cpu ops (gated delta net, rope, ssm_conv).
#include "qwen4_internal.h"
#include "quant.h"
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------- loading
static const gtensor *find_t(qwen4 *m, const char *name) {
    for (int i = 0; i < m->n_shards; i++) { const gtensor *t = gguf_tensor(&m->shard[i], name); if (t) return t; }
    return NULL;
}
static W get(qwen4 *m, const char *name, int required) {
    const gtensor *t = find_t(m, name);
    if (!t) { if (required) { fprintf(stderr, "missing tensor %s\n", name); exit(1); } return (W){0}; }
    return (W){ t->data, t->type, (int64_t)t->ne[0], (int64_t)t->ne[1], (int64_t)t->ne[2] };
}
static W getl(qwen4 *m, int il, const char *suffix, int required) {
    char n[128]; snprintf(n, sizeof n, "blk.%d.%s", il, suffix); return get(m, n, required);
}
static uint64_t kv_u(qwen4 *m, const char *k) {
    const gkv *v = gguf_find(&m->shard[0], k);
    if (!v) { fprintf(stderr, "missing key %s\n", k); exit(1); }
    return v->type == GT_F32 || v->type == GT_F64 ? (uint64_t)v->v.f : v->v.u;
}
static float kv_f(qwen4 *m, const char *k) { const gkv *v = gguf_find(&m->shard[0], k); return v ? (float)v->v.f : 0; }
static const gkv *kv_arr(qwen4 *m, const char *k) { return gguf_find(&m->shard[0], k); }
static float *falloc(size_t n) { float *p = calloc(n, sizeof(float)); if (!p) { fprintf(stderr, "oom\n"); exit(1); } return p; }

static void load_layer(qwen4 *m, int il) {
    layer *l = &m->L[il];
    l->hc_attn_norm = getl(m, il, "hc_attn_norm.weight", 1);
    l->hc_attn_up = getl(m, il, "hc_attn_up.weight", 1);
    l->hc_attn_down_inject = getl(m, il, "hc_attn_down_inject.weight", 1);
    l->hc_ffn_norm = getl(m, il, "hc_ffn_norm.weight", 1);
    l->hc_ffn_up = getl(m, il, "hc_ffn_up.weight", 1);
    l->hc_ffn_down_inject = getl(m, il, "hc_ffn_down_inject.weight", 1);
    if (l->recurrent) {
        l->qkvz = getl(m, il, "attn_qkv_gate.weight", 1);
        l->conv1d = getl(m, il, "ssm_conv1d.weight", 1);
        l->dt_bias = getl(m, il, "ssm_dt.bias", 1);
        l->ssm_a = getl(m, il, "ssm_a", 1);
        l->beta_alpha = getl(m, il, "ssm_beta_alpha.weight", 1);
        l->ssm_norm = getl(m, il, "ssm_norm.weight", 1);
        l->ssm_out = getl(m, il, "ssm_out.weight", 1);
    } else {
        l->wq = getl(m, il, "attn_q.weight", 1); l->wk = getl(m, il, "attn_k.weight", 1);
        l->wv = getl(m, il, "attn_v.weight", 1); l->wo = getl(m, il, "attn_output.weight", 1);
        l->q_norm = getl(m, il, "attn_q_norm.weight", 1); l->k_norm = getl(m, il, "attn_k_norm.weight", 1);
        if (l->compress > 0) {
            l->idx_q = getl(m, il, "indexer.q_proj.weight", 1); l->idx_k = getl(m, il, "indexer.k_proj.weight", 1);
            l->idx_qn = getl(m, il, "indexer.q_norm.weight", 1); l->idx_kn = getl(m, il, "indexer.k_norm.weight", 1);
        }
    }
    if (l->ple) {
        l->ple_key = getl(m, il, "ple_key.weight", 1); l->ple_value = getl(m, il, "ple_value.weight", 1);
        l->ple_norm_key = getl(m, il, "ple_norm_key.weight", 1);
        l->ple_norm_query = getl(m, il, "ple_norm_query.weight", 1);
        l->ple_norm_conv = getl(m, il, "ple_norm_conv.weight", 1);
        l->ple_conv1d = getl(m, il, "ple_conv1d.weight", 1);
    }
    l->gate_inp = getl(m, il, "ffn_gate_inp.weight", 1);
    l->gate_exps = getl(m, il, "ffn_gate_exps.weight", 1);
    l->up_exps = getl(m, il, "ffn_up_exps.weight", 1);
    l->down_exps = getl(m, il, "ffn_down_exps.weight", 1);
    l->gate_inp_shexp = getl(m, il, "ffn_gate_inp_shexp.weight", 1);
    l->gate_shexp = getl(m, il, "ffn_gate_shexp.weight", 1);
    l->up_shexp = getl(m, il, "ffn_up_shexp.weight", 1);
    l->down_shexp = getl(m, il, "ffn_down_shexp.weight", 1);
}

qwen4 *qwen4_load(const char *path, int n_ctx) {
    qwen4 *m = calloc(1, sizeof *m);
    if (gguf_open(&m->shard[0], path)) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    m->n_shards = 1;
    const gkv *sc = gguf_find(&m->shard[0], "split.count");
    if (sc && sc->v.u > 1) {                       // …-00001-of-0000N.gguf -> open siblings
        const char *p = strstr(path, "-00001-of-");
        if (!p) { fprintf(stderr, "split model: pass the -00001-of- shard\n"); return NULL; }
        for (int i = 2; i <= (int)sc->v.u && i <= MAX_SHARDS; i++) {
            char sp[1024]; snprintf(sp, sizeof sp, "%.*s-%05d%s", (int)(p - path), path, i, p + 6);
            if (gguf_open(&m->shard[m->n_shards++], sp)) { fprintf(stderr, "cannot open %s\n", sp); return NULL; }
        }
    }
    #define A "qwen4exp."
    m->n_layer = kv_u(m, A "block_count"); m->n_embd = kv_u(m, A "embedding_length");
    m->n_head = kv_u(m, A "attention.head_count"); m->n_head_kv = kv_u(m, A "attention.head_count_kv");
    m->idx_n_head = kv_u(m, A "attention.indexer.head_count"); m->idx_dim = kv_u(m, A "attention.indexer.key_length");
    m->idx_top_k = kv_u(m, A "attention.indexer.top_k");
    m->head_dim = kv_u(m, A "attention.key_length"); m->n_rot = kv_u(m, A "rope.dimension_count");
    m->rope_base = kv_f(m, A "rope.freq_base"); m->eps = kv_f(m, A "attention.layer_norm_rms_epsilon");
    m->n_expert = kv_u(m, A "expert_count"); m->n_expert_used = kv_u(m, A "expert_used_count");
    m->n_ff_exp = kv_u(m, A "expert_feed_forward_length"); m->n_ff_shexp = kv_u(m, A "expert_shared_feed_forward_length");
    m->ssm_conv_k = kv_u(m, A "ssm.conv_kernel"); m->ssm_d_state = kv_u(m, A "ssm.state_size");
    m->ssm_n_group = kv_u(m, A "ssm.group_count"); m->ssm_dt_rank = kv_u(m, A "ssm.time_step_rank");
    m->hc = kv_u(m, A "hyper_connection.count"); m->hc_lr = kv_u(m, A "hyper_connection.low_rank");
    m->ple_ngram = kv_u(m, A "ple.ngram_size"); m->ple_heads_per_ngram = kv_u(m, A "ple.heads_per_ngram");
    m->ple_conv_k = kv_u(m, A "ple.conv_kernel"); m->ple_eos = kv_u(m, A "ple.eos_token_id");
    m->ple_head_dim = kv_u(m, A "embedding_length_per_layer_input");
    m->ple_n_heads = (m->ple_ngram - 1) * m->ple_heads_per_ngram;
    memcpy(m->ple_mult, kv_arr(m, A "ple.layer_multipliers")->v.a.p, m->ple_ngram * 8);
    memcpy(m->ple_off, kv_arr(m, A "ple.head_offsets")->v.a.p, m->ple_n_heads * 8);
    memcpy(m->ple_vsz, kv_arr(m, A "ple.head_vocab_sizes")->v.a.p, m->ple_n_heads * 8);
    const gkv *rl = kv_arr(m, A "attention.recurrent_layers"), *cr = kv_arr(m, A "attention.compress_ratios"),
              *pl = kv_arr(m, A "ple.layers");
    for (int i = 0; i < m->n_layer; i++) {
        m->L[i].recurrent = rl->v.a.p[i];
        m->L[i].compress = ((const int32_t *)cr->v.a.p)[i];
    }
    for (uint64_t i = 0; i < pl->v.a.n; i++) m->L[((const int32_t *)pl->v.a.p)[i]].ple = 1;
    #undef A

    m->tok = tok_load(&m->shard[0]);
    m->tok_embd = get(m, "token_embd.weight", 1);
    m->n_vocab = (int)m->tok_embd.ne1;
    m->output = get(m, "output.weight", 0);
    if (!m->output.d) m->output = m->tok_embd;
    m->out_hc_norm = get(m, "output_hc_norm.weight", 1);
    m->out_hc_down = get(m, "output_hc_down.weight", 1);
    m->out_hc_up = get(m, "output_hc_up.weight", 1);
    m->ple_table = get(m, "per_layer_token_embd.weight", 1);

    for (int il = 0; il < m->n_layer; il++) load_layer(m, il);

    m->n_ctx = n_ctx;
    m->tokens = calloc(n_ctx, sizeof(int32_t));
    m->conv_state = calloc(m->n_layer, sizeof(float *)); m->ssm_state = calloc(m->n_layer, sizeof(float *));
    m->kcache = calloc(m->n_layer, sizeof(float *)); m->vcache = calloc(m->n_layer, sizeof(float *));
    int conv_ch = m->ssm_d_state * m->ssm_n_group * 2 + m->ssm_d_state * m->ssm_dt_rank;
    for (int il = 0; il < m->n_layer; il++) {
        if (m->L[il].recurrent) {
            m->conv_state[il] = falloc((size_t)(m->ssm_conv_k - 1) * conv_ch);
            m->ssm_state[il] = falloc((size_t)m->ssm_dt_rank * m->ssm_d_state * m->ssm_d_state);
        } else {
            // shortcut: f32 KV cache, ~40 KB/token over 10 layers; switch to f16 when n_ctx grows
            m->kcache[il] = falloc((size_t)n_ctx * m->n_head_kv * m->head_dim);
            m->vcache[il] = falloc((size_t)n_ctx * m->n_head_kv * m->head_dim);
        }
    }
    m->ple_hist = falloc((size_t)(m->ple_conv_k - 1) * m->ple_ngram * m->hc * m->n_embd);
    m->logits = falloc(m->n_vocab);
    return m;
}

// The nextn (MTP) layer of a separate GGUF becomes L[n_layer]: an attention layer plus its input projection and head mix.
// token_embd / output stay the main model's (the MTP file carries copies).
int qwen4_load_mtp(qwen4 *m, const char *path) {
    if (m->n_shards == MAX_SHARDS || m->n_layer + 1 > MAX_LAYERS) return -1;
    gguf *f = &m->shard[m->n_shards];
    if (gguf_open(f, path)) { fprintf(stderr, "cannot open %s\n", path); return -1; }
    m->n_shards++;
    const gkv *cr = gguf_find(f, "qwen4exp.attention.compress_ratios");
    if (!cr || cr->v.a.n <= (uint64_t)m->n_layer) { fprintf(stderr, "%s: no nextn layer\n", path); return -1; }
    int il = m->n_layer;
    m->L[il] = (layer){ .compress = ((const int32_t *)cr->v.a.p)[il] };
    load_layer(m, il);
    m->mtp_eh = getl(m, il, "nextn.eh_proj.weight", 1); m->mtp_enorm = getl(m, il, "nextn.enorm.weight", 1);
    m->mtp_hnorm = getl(m, il, "nextn.hnorm.weight", 1); m->mtp_head_norm = getl(m, il, "nextn.hc_head_norm.weight", 1);
    m->mtp_head_down = getl(m, il, "nextn.hc_head_down.weight", 1); m->mtp_head_up = getl(m, il, "nextn.hc_head_up.weight", 1);
    m->has_mtp = 1;
    // fault its pages in now, in parallel: each draft picks new experts, and a cold page costs more than the layer
    // (decode steps of 3.5 ms turned into 33 ms). token_embd / output are the main model's: skip the copies.
    dispatch_apply(f->n_tensors, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const gtensor *t = &f->t[i];
        if (!strncmp(t->name, "token_embd", 10) || !strncmp(t->name, "output", 6)) return;
        volatile uint8_t sink = 0;
        for (uint64_t o = 0; o < gguf_tensor_nbytes(t); o += 16384) sink += t->data[o];
        (void)sink;
    });
    return 0;
}

const tokenizer *qwen4_tok(const qwen4 *m) { return m->tok; }
int qwen4_n_vocab(const qwen4 *m) { return m->n_vocab; }
int qwen4_n_past(const qwen4 *m) { return m->n_past; }

void qwen4_reset(qwen4 *m) {
    int conv_ch = m->ssm_d_state * m->ssm_n_group * 2 + m->ssm_d_state * m->ssm_dt_rank;
    for (int il = 0; il < m->n_layer; il++) if (m->L[il].recurrent) {
        memset(m->conv_state[il], 0, sizeof(float) * (m->ssm_conv_k - 1) * conv_ch);
        memset(m->ssm_state[il], 0, sizeof(float) * m->ssm_dt_rank * m->ssm_d_state * m->ssm_d_state);
    }
    memset(m->ple_hist, 0, sizeof(float) * (m->ple_conv_k - 1) * m->ple_ngram * m->hc * m->n_embd);
    m->n_past = 0;
}

// ---------------------------------------------------------------- math helpers
static float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
static float silu(float x) { return x * sigm(x); }
static float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

static void wvec(const W *w, float *dst, int64_t n) { dequant_row(w->type, w->d, dst, n); }
static void mv(const W *w, const float *x, float *y) { matvec(w->type, w->d, x, y, w->ne0, w->ne1); }

// y = x / rms(x) * g   (g may be NULL)
static void rmsnorm(float *y, const float *x, const float *g, int n, float eps) {
    double s = 0; for (int i = 0; i < n; i++) s += (double)x[i] * x[i];
    float r = 1.0f / sqrtf((float)(s / n) + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * r * (g ? g[i] : 1.0f);
}

// NEOX rope on the first n_rot dims of a head (pairs i, i + n_rot/2)
static void rope(float *x, int pos, int n_rot, float base) {
    int half = n_rot / 2;
    for (int i = 0; i < half; i++) {
        float th = pos * powf(base, -2.0f * i / n_rot), c = cosf(th), s = sinf(th);
        float a = x[i], b = x[i + half];
        x[i] = a * c - b * s; x[i + half] = a * s + b * c;
    }
}

// ---------------------------------------------------------------- hyper-connections
// x: [hc][n_embd] residual streams. out: mixed [n_embd]. inject: [hc] or NULL.
static void hc_mix(qwen4 *m, const float *x, const W *wn, const W *wdown_inject, const W *wup, float *out, float *inject) {
    int E = m->n_embd, H = m->hc, HD = H * E, LR = m->hc_lr;
    float *g = falloc(HD), *xn = falloc(HD), *lo = falloc(wdown_inject->ne1), *gate = falloc(HD);
    wvec(wn, g, HD);
    for (int s = 0; s < H; s++) rmsnorm(xn + s * E, x + s * E, g + s * E, E, m->eps);
    mv(wdown_inject, xn, lo);                                  // [LR (+ H inject)]
    for (int i = 0; i < wdown_inject->ne1; i++) lo[i] *= 1.0f / H;
    if (inject) memcpy(inject, lo + LR, H * sizeof(float));
    for (int i = 0; i < LR; i++) lo[i] = silu(lo[i]);
    mv(wup, lo, gate);                                         // [HD]
    for (int i = 0; i < E; i++) {
        float a = 0;
        for (int s = 0; s < H; s++) a += xn[s * E + i] * sigm(gate[s * E + i]);
        out[i] = a / H;
    }
    free(g); free(xn); free(lo); free(gate);
}

static void hc_combine(qwen4 *m, float *res, const float *blk, const float *inject) {
    int E = m->n_embd;
    for (int s = 0; s < m->hc; s++) {
        float w = 2.0f * sigm(inject[s]);
        for (int i = 0; i < E; i++) res[s * E + i] += blk[i] * w;
    }
}

// ---------------------------------------------------------------- PLE n-gram embedding
void ple_rows(const qwen4 *m, int pos, uint64_t *rows) {
    int64_t ctx[8];
    int cut = 0;
    ctx[0] = m->tokens[pos];
    for (int s = 1; s < m->ple_ngram; s++) {
        int64_t t = cut || pos - s < 0 ? -1 : m->tokens[pos - s];
        cut = cut || t < 0 || t == m->ple_eos;
        ctx[s] = cut ? m->ple_eos : t;
    }
    for (int n = 2; n <= m->ple_ngram; n++) {
        uint64_t mixed = (uint64_t)ctx[0] * m->ple_mult[0];
        for (int j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * m->ple_mult[j];
        for (int g = 0; g < m->ple_heads_per_ngram; g++) {
            int h = (n - 2) * m->ple_heads_per_ngram + g;
            rows[h] = mixed % m->ple_vsz[h] + m->ple_off[h];
        }
    }
}

void ple_head(const qwen4 *m, uint64_t row, float *out) {
    int D = m->ple_head_dim;
    dequant_row(m->ple_table.type, (const uint8_t *)m->ple_table.d + row * row_bytes(m->ple_table.type, D), out, D);
}

void ple_gather(qwen4 *m, int pos, float *emb) {
    uint64_t rows[32];
    ple_rows(m, pos, rows);
    for (int h = 0; h < m->ple_n_heads; h++) ple_head(m, rows[h], emb + h * m->ple_head_dim);
}

static void ple(qwen4 *m, layer *l, float *res) {
    int E = m->n_embd, H = m->hc, HD = H * E, D = m->ple_head_dim, NH = m->ple_n_heads;
    float *emb = falloc(NH * D);
    ple_gather(m, m->n_past, emb);
    float *key = falloc(HD), *val = falloc(E), *wk = falloc(HD), *wq = falloc(HD), *wc = falloc(HD), *q = falloc(HD);
    mv(&l->ple_key, emb, key); mv(&l->ple_value, emb, val);
    wvec(&l->ple_norm_key, wk, HD); wvec(&l->ple_norm_query, wq, HD); wvec(&l->ple_norm_conv, wc, HD);
    float *gated = falloc(HD), *nrm = falloc(HD);
    for (int s = 0; s < H; s++) {
        rmsnorm(key + s * E, key + s * E, wk + s * E, E, m->eps);
        rmsnorm(q + s * E, res + s * E, wq + s * E, E, m->eps);
        float d = 0; for (int i = 0; i < E; i++) d += key[s * E + i] * q[s * E + i];
        d /= sqrtf((float)E);
        float mag = sqrtf(fmaxf(fabsf(d), 1e-6f));
        float gate = sigm(d > 0 ? mag : d < 0 ? -mag : 0);
        for (int i = 0; i < E; i++) gated[s * E + i] = val[i] * gate;
        rmsnorm(nrm + s * E, gated + s * E, wc + s * E, E, m->eps);
    }
    // depthwise causal conv, kernel K dilated by ngram: out[c] = sum_k w[k,c] * x[c, t-(K-1-k)*dil]
    int K = m->ple_conv_k, dil = m->ple_ngram, hist = (K - 1) * dil;
    float *wconv = falloc((size_t)K * HD); wvec(&l->ple_conv1d, wconv, (int64_t)K * HD);
    for (int c = 0; c < HD; c++) {
        float a = wconv[c * K + K - 1] * nrm[c];
        for (int k = 0; k < K - 1; k++) a += wconv[c * K + k] * m->ple_hist[(size_t)(hist - (K - 1 - k) * dil) * HD + c];
        res[c] += gated[c] + silu(a);
    }
    memmove(m->ple_hist, m->ple_hist + HD, sizeof(float) * (hist - 1) * HD);   // history rows: oldest first
    memcpy(m->ple_hist + (size_t)(hist - 1) * HD, nrm, sizeof(float) * HD);
    free(emb); free(key); free(val); free(wk); free(wq); free(wc); free(q); free(gated); free(nrm); free(wconv);
}

// ---------------------------------------------------------------- token mixers
static void linear_attn(qwen4 *m, int il, const float *x, float *out) {
    layer *l = &m->L[il];
    int Dk = m->ssm_d_state, HK = m->ssm_n_group, HV = m->ssm_dt_rank;
    int key_dim = Dk * HK, val_dim = Dk * HV, conv_ch = 2 * key_dim + val_dim, K = m->ssm_conv_k;
    float *qkvz = falloc(l->qkvz.ne1), *ba = falloc(2 * HV);
    mv(&l->qkvz, x, qkvz); mv(&l->beta_alpha, x, ba);
    float *z = qkvz + conv_ch;
    // causal conv over [state(K-1) ; x], then silu
    float *w = falloc((size_t)K * conv_ch), *cs = m->conv_state[il], *conv = falloc(conv_ch);
    wvec(&l->conv1d, w, (int64_t)K * conv_ch);
    for (int c = 0; c < conv_ch; c++) {
        float a = w[c * K + K - 1] * qkvz[c];
        for (int k = 0; k < K - 1; k++) a += w[c * K + k] * cs[k * conv_ch + c];
        conv[c] = silu(a);
    }
    memmove(cs, cs + conv_ch, sizeof(float) * (K - 2) * conv_ch);
    memcpy(cs + (size_t)(K - 2) * conv_ch, qkvz, sizeof(float) * conv_ch);
    float *q = conv, *k = conv + key_dim, *v = conv + 2 * key_dim;
    for (int h = 0; h < HK; h++) {   // l2 norm: x / sqrt(sum x^2 + eps)
        float sq = 0, sk = 0;
        for (int i = 0; i < Dk; i++) { sq += q[h * Dk + i] * q[h * Dk + i]; sk += k[h * Dk + i] * k[h * Dk + i]; }
        sq = 1.0f / sqrtf(sq + m->eps); sk = 1.0f / sqrtf(sk + m->eps);
        for (int i = 0; i < Dk; i++) { q[h * Dk + i] *= sq; k[h * Dk + i] *= sk; }
    }
    float dtb_[64], a__[64], nw_[256];
    wvec(&l->dt_bias, dtb_, HV); wvec(&l->ssm_a, a__, HV); wvec(&l->ssm_norm, nw_, Dk);
    const float *dtb = dtb_, *a_ = a__, *nw = nw_;   // blocks cannot capture arrays
    float *o = falloc(val_dim);
    float scale = 1.0f / sqrtf((float)Dk);
    dispatch_apply(HV, DISPATCH_APPLY_AUTO, ^(size_t hv) {
        int hk = (int)hv % HK;                      // v head -> k head: tiled, as ggml (iv1 % nek1)
        float beta = sigm(ba[hv]);
        float decay = expf(softplus(ba[HV + hv] + dtb[hv]) * a_[hv]);
        float *S = m->ssm_state[il] + hv * Dk * Dk;  // S[j*Dk + i]: row j = value index
        const float *kk = k + hk * Dk, *qq = q + hk * Dk, *vv = v + hv * Dk;
        for (int j = 0; j < Dk; j++) {
            float *r = S + j * Dk, s = 0;
            for (int i = 0; i < Dk; i++) { r[i] *= decay; s += r[i] * kk[i]; }
            float d = (vv[j] - s) * beta, a = 0;
            for (int i = 0; i < Dk; i++) { r[i] += kk[i] * d; a += r[i] * qq[i]; }
            o[hv * Dk + j] = a * scale;
        }
        // gated RMS norm per head: norm(o) * w * sigmoid(z)
        float *oh = o + hv * Dk;
        rmsnorm(oh, oh, nw, Dk, m->eps);
        for (int j = 0; j < Dk; j++) oh[j] *= sigm(z[hv * Dk + j]);
    });
    mv(&l->ssm_out, o, out);
    free(qkvz); free(ba); free(w); free(conv); free(o);
}

// dense causal attention. shortcut: exact QSA equivalent while n_past <= indexer_top_k (2048); add the indexer for longer contexts
static void full_attn(qwen4 *m, int il, const float *x, float *out) {
    layer *l = &m->L[il];
    int D = m->head_dim, NH = m->n_head, NKV = m->n_head_kv, pos = m->n_past, kvd = NKV * D;
    float *qf = falloc(l->wq.ne1), *kc = m->kcache[il] + (size_t)pos * kvd, *vc = m->vcache[il] + (size_t)pos * kvd;
    mv(&l->wq, x, qf); mv(&l->wk, x, kc); mv(&l->wv, x, vc);
    float qn[512], kn[512];
    wvec(&l->q_norm, qn, D); wvec(&l->k_norm, kn, D);
    float *q = falloc(NH * D), *gate = falloc(NH * D), *att = falloc(NH * D);
    for (int h = 0; h < NH; h++) {
        rmsnorm(q + h * D, qf + h * 2 * D, qn, D, m->eps);
        memcpy(gate + h * D, qf + h * 2 * D + D, D * sizeof(float));
        rope(q + h * D, pos, m->n_rot, m->rope_base);
    }
    for (int h = 0; h < NKV; h++) { rmsnorm(kc + h * D, kc + h * D, kn, D, m->eps); rope(kc + h * D, pos, m->n_rot, m->rope_base); }
    float scale = 1.0f / sqrtf((float)D);
    int n = pos + 1;
    dispatch_apply(NH, DISPATCH_APPLY_AUTO, ^(size_t h) {
        int kh = (int)h / (NH / NKV);
        float *sc = falloc(n), mx = -INFINITY, sum = 0;
        for (int t = 0; t < n; t++) {
            const float *kt = m->kcache[il] + (size_t)t * kvd + kh * D; float s = 0;
            for (int i = 0; i < D; i++) s += q[h * D + i] * kt[i];
            sc[t] = s * scale; if (sc[t] > mx) mx = sc[t];
        }
        for (int t = 0; t < n; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
        float *a = att + h * D;
        for (int t = 0; t < n; t++) {
            const float *vt = m->vcache[il] + (size_t)t * kvd + kh * D; float p = sc[t] / sum;
            for (int i = 0; i < D; i++) a[i] += p * vt[i];
        }
        for (int i = 0; i < D; i++) a[i] *= sigm(gate[h * D + i]);
        free(sc);
    });
    mv(&l->wo, att, out);
    free(qf); free(q); free(gate); free(att);
}

// ---------------------------------------------------------------- MoE
static void ffn_swiglu(const W *g, const W *u, const W *d, int64_t eoff_g, int64_t eoff_d, const float *x, float *out, int ff) {
    W gg = *g, uu = *u, dd = *d;
    gg.d = (const uint8_t *)g->d + eoff_g; uu.d = (const uint8_t *)u->d + eoff_g; dd.d = (const uint8_t *)d->d + eoff_d;
    gg.ne1 = uu.ne1 = ff;
    float *a = falloc(ff), *b = falloc(ff);
    mv(&gg, x, a); mv(&uu, x, b);
    for (int i = 0; i < ff; i++) a[i] = silu(a[i]) * b[i];
    mv(&dd, a, out);
    free(a); free(b);
}

static void moe(qwen4 *m, int il, const float *x, float *out) {
    layer *l = &m->L[il];
    int E = m->n_embd, NE = m->n_expert, K = m->n_expert_used, FF = m->n_ff_exp;
    float *lg = falloc(NE), mx = -INFINITY, sum = 0;
    mv(&l->gate_inp, x, lg);
    for (int e = 0; e < NE; e++) if (lg[e] > mx) mx = lg[e];
    for (int e = 0; e < NE; e++) { lg[e] = expf(lg[e] - mx); sum += lg[e]; }
    for (int e = 0; e < NE; e++) lg[e] /= sum;
    int sel[64]; float wsel[64], wsum = 0;
    for (int k = 0; k < K; k++) {             // top-k by probability
        int best = -1;
        for (int e = 0; e < NE; e++) {
            int used = 0; for (int j = 0; j < k; j++) used |= sel[j] == e;
            if (!used && (best < 0 || lg[e] > lg[best])) best = e;
        }
        sel[k] = best; wsel[k] = lg[best]; wsum += wsel[k];
    }
    if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
    memset(out, 0, E * sizeof(float));
    size_t gu_bytes = row_bytes(l->gate_exps.type, E) * FF, d_bytes = row_bytes(l->down_exps.type, FF) * E;
    float *eo = falloc(E);
    for (int k = 0; k < K; k++) {
        ffn_swiglu(&l->gate_exps, &l->up_exps, &l->down_exps, sel[k] * gu_bytes, sel[k] * d_bytes, x, eo, FF);
        float w = wsel[k] / wsum;
        for (int i = 0; i < E; i++) out[i] += w * eo[i];
    }
    // shared expert with its own sigmoid gate
    ffn_swiglu(&l->gate_shexp, &l->up_shexp, &l->down_shexp, 0, 0, x, eo, m->n_ff_shexp);
    float sg = sigm(dot_row(l->gate_inp_shexp.type, l->gate_inp_shexp.d, x, E));
    for (int i = 0; i < E; i++) out[i] += sg * eo[i];
    free(lg); free(eo);
}

// ---------------------------------------------------------------- forward
float *qwen4_step(qwen4 *m, int32_t token) {
    if (m->n_past >= m->n_ctx) return NULL;
    int E = m->n_embd, H = m->hc;
    m->tokens[m->n_past] = token;
    float *res = falloc((size_t)H * E), *cur = falloc(E), *blk = falloc(E), inject[16];
    dequant_row(m->tok_embd.type, (const uint8_t *)m->tok_embd.d + (size_t)token * row_bytes(m->tok_embd.type, E), cur, E);
    for (int s = 0; s < H; s++) memcpy(res + s * E, cur, E * sizeof(float));

    for (int il = 0; il < m->n_layer; il++) {
        layer *l = &m->L[il];
        if (l->ple) ple(m, l, res);
        hc_mix(m, res, &l->hc_attn_norm, &l->hc_attn_down_inject, &l->hc_attn_up, cur, inject);
        if (l->recurrent) linear_attn(m, il, cur, blk); else full_attn(m, il, cur, blk);
        hc_combine(m, res, blk, inject);
        hc_mix(m, res, &l->hc_ffn_norm, &l->hc_ffn_down_inject, &l->hc_ffn_up, cur, inject);
        moe(m, il, cur, blk);
        hc_combine(m, res, blk, inject);
    }
    hc_mix(m, res, &m->out_hc_norm, &m->out_hc_down, &m->out_hc_up, cur, NULL);
    mv(&m->output, cur, m->logits);
    m->n_past++;
    free(res); free(cur); free(blk);
    return m->logits;
}

// test hook: the CPU and GPU paths keep separate state but share the token history and n_past
void qwen4_set_n_past(qwen4 *m, int n) { m->n_past = n; }
