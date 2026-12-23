// Qwen4-35B-A3B forward pass, one token at a time, float32 activations, weights read from mmap.
// Reference: llama.cpp src/models/qwen4exp.cpp (graph), ggml-cpu ops (gated delta net, rope, ssm_conv).
#include "metalmoe_internal.h"
#include "gpu_params.h"
#include "quant.h"
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------- loading
static const gtensor *find_t(metalmoe *m, const char *name) {
    for (int i = 0; i < m->n_shards; i++) { const gtensor *t = gguf_tensor(&m->shard[i], name); if (t) return t; }
    return NULL;
}
static W get(metalmoe *m, const char *name, int required) {
    const gtensor *t = find_t(m, name);
    if (!t) { if (required) { fprintf(stderr, "missing tensor %s\n", name); exit(1); } return (W){0}; }
    return (W){ t->data, t->type, (int64_t)t->ne[0], (int64_t)t->ne[1], (int64_t)t->ne[2] };
}
static W getl(metalmoe *m, int il, const char *suffix, int required) {
    char n[128]; snprintf(n, sizeof n, "blk.%d.%s", il, suffix); return get(m, n, required);
}
static uint64_t kv_u(metalmoe *m, const char *k) {
    const gkv *v = gguf_find(&m->shard[0], k);
    if (!v) { fprintf(stderr, "missing key %s\n", k); exit(1); }
    return v->type == GT_F32 || v->type == GT_F64 ? (uint64_t)v->v.f : v->v.u;
}
static float kv_f(metalmoe *m, const char *k) { const gkv *v = gguf_find(&m->shard[0], k); return v ? (float)v->v.f : 0; }
static float *falloc(size_t n) { float *p = calloc(n, sizeof(float)); if (!p) { fprintf(stderr, "oom\n"); exit(1); } return p; }

// The model file is input: every value that sizes an array or indexes memory is checked before use.
static void need(int ok, const char *what) { if (!ok) { fprintf(stderr, "bad model: %s\n", what); exit(1); } }
static const gkv *arr_of(const gguf *g, const char *k, int et, uint64_t n) {
    const gkv *v = gguf_find(g, k);
    need(v && v->type == GT_ARR && v->v.a.et == et && v->v.a.n >= n, k);
    return v;
}
// a weight of the expected shape (ne2 = 1 for matrices, ne1 = ne2 = 1 for vectors)
static W shaped(W w, const char *name, int64_t ne0, int64_t ne1, int64_t ne2) {
    if (w.d && (w.ne0 != ne0 || w.ne1 != ne1 || w.ne2 != ne2)) {
        fprintf(stderr, "bad model: %s is [%lld,%lld,%lld], expected [%lld,%lld,%lld]\n", name, (long long)w.ne0,
                (long long)w.ne1, (long long)w.ne2, (long long)ne0, (long long)ne1, (long long)ne2);
        exit(1);
    }
    return w;
}
#define GETL(field, suffix, a, b, c) l->field = shaped(getl(m, l->src, suffix, 1), suffix, a, b, c)

static void load_layer(metalmoe *m, int il) {
    layer *l = &m->L[il];
    int64_t E = m->n_embd, HD = E * m->hc, LR = m->hc_lr, Dk = m->ssm_d_state, VD = Dk * m->ssm_dt_rank;
    int64_t C = 2 * Dk * m->ssm_n_group + VD, QD = (int64_t)m->n_head * m->head_dim, KD = (int64_t)m->n_head_kv * m->head_dim;
    GETL(hc_attn_norm, "hc_attn_norm.weight", HD, 1, 1);
    GETL(hc_attn_up, "hc_attn_up.weight", LR, HD, 1);
    GETL(hc_attn_down_inject, "hc_attn_down_inject.weight", HD, LR + m->hc, 1);
    GETL(hc_ffn_norm, "hc_ffn_norm.weight", HD, 1, 1);
    GETL(hc_ffn_up, "hc_ffn_up.weight", LR, HD, 1);
    GETL(hc_ffn_down_inject, "hc_ffn_down_inject.weight", HD, LR + m->hc, 1);
    if (l->recurrent) {
        GETL(qkvz, "attn_qkv_gate.weight", E, C + VD, 1);
        GETL(conv1d, "ssm_conv1d.weight", m->ssm_conv_k, C, 1);
        GETL(dt_bias, "ssm_dt.bias", m->ssm_dt_rank, 1, 1);
        GETL(ssm_a, "ssm_a", m->ssm_dt_rank, 1, 1);
        GETL(beta_alpha, "ssm_beta_alpha.weight", E, 2 * m->ssm_dt_rank, 1);
        GETL(ssm_norm, "ssm_norm.weight", Dk, 1, 1);
        GETL(ssm_out, "ssm_out.weight", VD, E, 1);
    } else {
        GETL(wq, "attn_q.weight", E, 2 * QD, 1); GETL(wk, "attn_k.weight", E, KD, 1);
        GETL(wv, "attn_v.weight", E, KD, 1); GETL(wo, "attn_output.weight", QD, E, 1);
        GETL(q_norm, "attn_q_norm.weight", m->head_dim, 1, 1); GETL(k_norm, "attn_k_norm.weight", m->head_dim, 1, 1);
        if (l->compress > 0) {
            GETL(idx_q, "indexer.q_proj.weight", E, (int64_t)m->idx_n_head * m->idx_dim, 1);
            GETL(idx_k, "indexer.k_proj.weight", E, m->idx_dim, 1);
            GETL(idx_qn, "indexer.q_norm.weight", m->idx_dim, 1, 1); GETL(idx_kn, "indexer.k_norm.weight", m->idx_dim, 1, 1);
        }
    }
    if (l->ple) {
        int64_t NPLE = (int64_t)m->ple_n_heads * m->ple_head_dim;
        GETL(ple_key, "ple_key.weight", NPLE, HD, 1); GETL(ple_value, "ple_value.weight", NPLE, E, 1);
        GETL(ple_norm_key, "ple_norm_key.weight", HD, 1, 1);
        GETL(ple_norm_query, "ple_norm_query.weight", HD, 1, 1);
        GETL(ple_norm_conv, "ple_norm_conv.weight", HD, 1, 1);
        GETL(ple_conv1d, "ple_conv1d.weight", m->ple_conv_k, HD, 1);
    }
    GETL(gate_inp, "ffn_gate_inp.weight", E, m->n_expert, 1);
    GETL(gate_exps, "ffn_gate_exps.weight", E, m->n_ff_exp, m->n_expert);
    GETL(up_exps, "ffn_up_exps.weight", E, m->n_ff_exp, m->n_expert);
    GETL(down_exps, "ffn_down_exps.weight", m->n_ff_exp, E, m->n_expert);
    GETL(gate_inp_shexp, "ffn_gate_inp_shexp.weight", E, 1, 1);
    GETL(gate_shexp, "ffn_gate_shexp.weight", E, m->n_ff_shexp, 1);
    GETL(up_shexp, "ffn_up_shexp.weight", E, m->n_ff_shexp, 1);
    GETL(down_shexp, "ffn_down_shexp.weight", m->n_ff_shexp, E, 1);
}

// Sizes the code and the kernels hold in fixed arrays or threadgroups (see the arrays they index).
static void check_hparams(metalmoe *m) {
    need(m->n_layer > 0 && m->n_layer < MAX_LAYERS, "block_count (1..63: one slot stays for the MTP layer)");
    need(m->n_embd > 0 && m->n_embd % 256 == 0, "embedding_length (a multiple of 256)");
    need(m->hc > 0 && m->hc <= 16 && m->hc_lr > 0 && m->hc_lr % 32 == 0, "hyper_connection count (<= 16) / low_rank");
    need(m->n_head > 0 && m->n_head_kv > 0 && m->n_head % m->n_head_kv == 0 && m->n_head / m->n_head_kv <= 32, "head counts");
    need(m->head_dim > 0 && m->head_dim <= 256 && m->head_dim % 32 == 0, "key_length (<= 256, a multiple of 32)");
    need(m->n_rot > 0 && m->n_rot <= m->head_dim && m->n_rot % 2 == 0 && m->n_rot <= m->idx_dim, "rope dimension_count");
    need(m->idx_n_head > 0 && m->idx_dim > 0 && m->idx_dim <= 256 && m->idx_dim % 4 == 0 &&
         m->idx_n_head * m->idx_dim <= 1024 && m->idx_top_k > 0, "indexer sizes");
    need(m->n_expert > 0 && m->n_expert <= 256 && m->n_expert_used > 0 && m->n_expert_used <= m->n_expert &&
         m->n_expert_used <= 64, "expert counts (<= 256, used <= 64)");
    need(m->n_ff_exp > 0 && m->n_ff_exp % 256 == 0 && m->n_ff_shexp > 0 && m->n_ff_shexp % 256 == 0, "expert widths");
    need(m->ssm_conv_k >= 2 && m->ssm_conv_k <= 9, "ssm conv_kernel (2..9)");
    need(m->ssm_d_state > 0 && m->ssm_d_state <= 128 && m->ssm_d_state % 32 == 0, "ssm state_size (<= 128)");
    need(m->ssm_n_group > 0 && m->ssm_dt_rank > 0 && m->ssm_dt_rank <= 64 && m->ssm_dt_rank % m->ssm_n_group == 0, "ssm heads");
    need(m->ple_ngram >= 2 && m->ple_ngram <= 8 && m->ple_heads_per_ngram > 0 && m->ple_n_heads <= 32, "ple n-gram sizes");
    need(m->ple_conv_k >= 2 && (m->ple_conv_k - 1) * m->ple_ngram <= 16, "ple conv history (<= 16 rows)");
    need(m->ple_head_dim > 0 && m->ple_head_dim % 32 == 0, "ple head dim");
}

// METALMOE_ABLATE=edit.safetensors: a directional-ablation edit, W' = W - s B Bᵀ W on the hidden (output) dimension of a
// layer's residual writers (attention output, routed and shared expert down projections), as OpenUncensored publishes
// it. Applied to the block outputs instead, y -= s B (Bᵀ y): the same result, since the writers of a layer must share
// B and s and their outputs are summed linearly. Keys: model.language_model.layers.<il>.<writer>.B (F32 [E, k]) and .s.
static const uint8_t *st_find(const char *h, const uint8_t *d, uint64_t dn, int il, const char *w, const char *suf,
                              uint64_t *nb) {
    char key[192]; snprintf(key, sizeof key, "\"model.language_model.layers.%d.%s.%s\"", il, w, suf);
    const char *k = strstr(h, key), *end, *o, *t;
    if (!k) return NULL;
    end = strchr(k, '}'); o = strstr(k, "\"data_offsets\""); t = strstr(k, "\"dtype\"");
    char dt[8] = ""; unsigned long long a = 0, b = 0;
    need(end && o && t && o < end && t < end && sscanf(t + 7, " : \"%7[^\"]\"", dt) == 1 && !strcmp(dt, "F32") &&
         sscanf(o + 14, " : [ %llu , %llu ]", &a, &b) == 2 && a <= b && b <= dn, "METALMOE_ABLATE: tensor entry");
    *nb = b - a;
    return d + a;
}
static void load_ablate(metalmoe *m) {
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
    const uint8_t *d = buf + 8 + hn; uint64_t dn = n - 8 - hn, E = m->n_embd;
    static const char *wr[] = { "linear_attn.out_proj.weight", "self_attn.o_proj.weight", "mlp.experts.down_proj",
                                "mlp.shared_expert.down_proj.weight" };
    int found = 0, total = 0;
    for (const char *p = h; (p = strstr(p, "\"data_offsets\"")); p++) total++;
    for (int il = 0; il < m->n_layer; il++)
        for (int w = 0; w < 4; w++) {
            uint64_t nb, ns; float s;
            const uint8_t *B = st_find(h, d, dn, il, wr[w], "B", &nb), *sp = st_find(h, d, dn, il, wr[w], "s", &ns);
            if (!B && !sp) continue;
            need(B && sp && ns == 4 && nb % (4 * E) == 0 && nb / (4 * E) >= 1 && nb / (4 * E) <= 8, "METALMOE_ABLATE: B [E, k<=8], s [1]");
            memcpy(&s, sp, 4);
            found += 2;
            if (!m->abl[il]) {
                need(!m->abl_k || (uint64_t)m->abl_k == nb / (4 * E), "METALMOE_ABLATE: one rank k for every layer");
                m->abl_k = nb / (4 * E); m->abl_s[il] = s;
                m->abl[il] = falloc(nb / 4); memcpy(m->abl[il], B, nb);
            } else need(nb == 4 * E * m->abl_k && !memcmp(m->abl[il], B, nb) && s == m->abl_s[il],
                        "METALMOE_ABLATE: the writers of a layer have different edits");
        }
    // a layer with only some of its writers edited, or an edit of another tensor, is not this transform
    for (int il = 0; il < m->n_layer; il++) if (m->abl[il]) {
        int c = 0; uint64_t nb;
        for (int w = 0; w < 4; w++) c += st_find(h, d, dn, il, wr[w], "B", &nb) != NULL;
        need(c == 3, "METALMOE_ABLATE: a layer must edit its attention output and both expert down projections");
    }
    need(found > 0 && found == total, "METALMOE_ABLATE: edits of tensors other than the residual writers");
    m->abl_key = 1469598103934665603ull;
    for (long i = 0; i < n; i++) m->abl_key = (m->abl_key ^ buf[i]) * 1099511628211ull;
    fprintf(stderr, "METALMOE_ABLATE: %d tensors edited, rank %d\n", found / 2, m->abl_k);
    free(h); free(buf);
}
uint64_t metalmoe_weights_key(const metalmoe *m) { return m->abl_key; }

// METALMOE_LOOP=a:b:n: blocks a..b run n times in all, a looped transformer. The repeats share the weights, with their own
// caches and recurrent states; they skip PLE (one conv history, fed once per token). Experimental: Qwen4 was not trained so.
static void load_loop(metalmoe *m) {
    const char *s = getenv("METALMOE_LOOP"); int a, b, n;
    if (!s || !*s) return;
    need(sscanf(s, "%d:%d:%d", &a, &b, &n) == 3 && a >= 0 && a <= b && b < m->n_layer && n >= 1, "METALMOE_LOOP a:b:n");
    int span = b - a + 1, add = (n - 1) * span, tail = m->n_layer - b - 1;
    need(m->n_layer + add < MAX_LAYERS, "METALMOE_LOOP: 63 layer visits at most (one slot stays for the MTP layer)");
    memmove(m->L + b + 1 + add, m->L + b + 1, tail * sizeof *m->L);
    memmove(m->abl + b + 1 + add, m->abl + b + 1, tail * sizeof *m->abl);
    memmove(m->abl_s + b + 1 + add, m->abl_s + b + 1, tail * sizeof *m->abl_s);
    for (int i = 0; i < add; i++) {
        int d = b + 1 + i, o = a + i % span;
        m->L[d] = m->L[o]; m->L[d].ple = 0; m->abl[d] = m->abl[o]; m->abl_s[d] = m->abl_s[o];
    }
    m->n_layer += add;
    m->abl_key = (m->abl_key ^ ((uint64_t)a << 40 | (uint64_t)b << 20 | (uint64_t)n)) * 1099511628211ull;   // other snapshots
    fprintf(stderr, "METALMOE_LOOP: blocks %d..%d x%d, %d layer visits\n", a, b, n, m->n_layer);
}

metalmoe *metalmoe_load(const char *path, int n_ctx) {
    metalmoe *m = calloc(1, sizeof *m);
    if (!(m->n_shards = gguf_open_all(m->shard, MAX_SHARDS, path))) return NULL;
    need(n_ctx > 0, "n_ctx");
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
    check_hparams(m);
    const gguf *g0 = &m->shard[0];
    memcpy(m->ple_mult, arr_of(g0, A "ple.layer_multipliers", GT_U64, m->ple_ngram)->v.a.p, m->ple_ngram * 8);
    memcpy(m->ple_off, arr_of(g0, A "ple.head_offsets", GT_U64, m->ple_n_heads)->v.a.p, m->ple_n_heads * 8);
    memcpy(m->ple_vsz, arr_of(g0, A "ple.head_vocab_sizes", GT_U64, m->ple_n_heads)->v.a.p, m->ple_n_heads * 8);
    const gkv *rl = arr_of(g0, A "attention.recurrent_layers", GT_BOOL, m->n_layer),
              *cr = arr_of(g0, A "attention.compress_ratios", GT_I32, m->n_layer), *pl = arr_of(g0, A "ple.layers", GT_I32, 0);
    for (int i = 0; i < m->n_layer; i++) {
        m->L[i].src = i;
        m->L[i].recurrent = rl->v.a.p[i] != 0;
        int32_t c; memcpy(&c, cr->v.a.p + 4 * i, 4);
        need(c >= 0 && c <= 64 && (c == 0 || 4 % c == 0), "compress_ratios (0, 1, 2 or 4: pools tile the attention key chunks)");
        m->L[i].compress = m->L[i].recurrent ? 0 : c;
    }
    // the GPU rope interleaves t/h/w pair by pair (mrope_pos): sections 11/11/10 of the 32 pairs, as in llama.cpp IMROPE
    const gkv *rs = arr_of(g0, A "rope.dimension_sections", GT_I32, 4);
    int32_t sec[4]; memcpy(sec, rs->v.a.p, sizeof sec);
    need(m->n_rot == 64 && sec[0] == 11 && sec[1] == 11 && sec[2] == 10 && sec[3] == 0, "rope.dimension_sections (11, 11, 10, 0)");
    for (uint64_t i = 0; i < pl->v.a.n; i++) {
        int32_t il; memcpy(&il, pl->v.a.p + 4 * i, 4);
        need(il >= 0 && il < m->n_layer, "ple.layers index");
        m->L[il].ple = 1;
    }
    #undef A

    m->tok = tok_load(&m->shard[0]);
    need(m->tok != NULL, "tokenizer");
    m->img_pad = tok_find(m->tok, "<|image_pad|>");
    m->tok_embd = get(m, "token_embd.weight", 1);
    m->n_vocab = (int)m->tok_embd.ne1;
    need(m->tok_embd.ne0 == m->n_embd && m->tok_embd.ne2 == 1 && m->n_vocab > 0 && tok_n_vocab(m->tok) <= m->n_vocab,
         "token_embd shape / vocabulary");
    int64_t E = m->n_embd, HD = E * m->hc;
    m->output = shaped(get(m, "output.weight", 0), "output.weight", E, m->n_vocab, 1);
    if (!m->output.d) m->output = m->tok_embd;
    m->out_hc_norm = shaped(get(m, "output_hc_norm.weight", 1), "output_hc_norm.weight", HD, 1, 1);
    m->out_hc_down = shaped(get(m, "output_hc_down.weight", 1), "output_hc_down.weight", HD, m->hc_lr, 1);
    m->out_hc_up = shaped(get(m, "output_hc_up.weight", 1), "output_hc_up.weight", m->hc_lr, HD, 1);
    m->ple_table = get(m, "per_layer_token_embd.weight", 1);
    need(m->ple_table.ne0 == m->ple_head_dim && m->ple_table.ne2 == 1, "per_layer_token_embd shape");
    for (int h = 0; h < m->ple_n_heads; h++)   // every hashed row (mod vsz, plus the offset) inside the table
        need(m->ple_vsz[h] > 0 && m->ple_off[h] <= (uint64_t)m->ple_table.ne1 &&
             m->ple_vsz[h] <= (uint64_t)m->ple_table.ne1 - m->ple_off[h], "ple head offsets / vocab sizes");

    for (int il = 0; il < m->n_layer; il++) load_layer(m, il);
    load_ablate(m);
    load_loop(m);

    m->n_ctx = n_ctx;
    m->tokens = calloc(n_ctx, sizeof(int32_t));
    m->rmargin = falloc(n_ctx); m->route = calloc(n_ctx, sizeof(uint32_t));
    m->conv_state = calloc(m->n_layer, sizeof(float *)); m->ssm_state = calloc(m->n_layer, sizeof(float *));
    m->kcache = calloc(m->n_layer, sizeof(float *)); m->vcache = calloc(m->n_layer, sizeof(float *));
    m->ikr = calloc(m->n_layer, sizeof(float *)); m->ikp = calloc(m->n_layer, sizeof(float *));
    int conv_ch = m->ssm_d_state * m->ssm_n_group * 2 + m->ssm_d_state * m->ssm_dt_rank;
    for (int il = 0; il < m->n_layer; il++) {
        if (m->L[il].recurrent) {
            m->conv_state[il] = falloc((size_t)(m->ssm_conv_k - 1) * conv_ch);
            m->ssm_state[il] = falloc((size_t)m->ssm_dt_rank * m->ssm_d_state * m->ssm_d_state);
        } else {
            // shortcut: f32 KV cache, ~40 KB/token over 10 layers; switch to f16 when n_ctx grows
            m->kcache[il] = falloc((size_t)n_ctx * m->n_head_kv * m->head_dim);
            m->vcache[il] = falloc((size_t)n_ctx * m->n_head_kv * m->head_dim);
            if (m->L[il].compress > 0) {
                m->ikr[il] = falloc((size_t)m->L[il].compress * m->idx_dim);
                m->ikp[il] = falloc((size_t)(n_ctx / m->L[il].compress + 1) * m->idx_dim);
            }
        }
    }
    m->ple_hist = falloc((size_t)(m->ple_conv_k - 1) * m->ple_ngram * m->hc * m->n_embd);
    m->logits = falloc(m->n_vocab);
    return m;
}

// The nextn (MTP) layer of a separate GGUF becomes L[n_layer]: an attention layer plus its input projection and head mix.
// token_embd / output stay the main model's (the MTP file carries copies).
int metalmoe_load_mtp(metalmoe *m, const char *path) {
    if (m->n_shards == MAX_SHARDS || m->n_layer + 1 > MAX_LAYERS) return -1;
    gguf *f = &m->shard[m->n_shards];
    if (gguf_open(f, path)) { fprintf(stderr, "cannot open %s\n", path); return -1; }
    m->n_shards++;
    const gkv *cr = gguf_find(f, "qwen4exp.attention.compress_ratios");
    if (!cr || cr->type != GT_ARR || cr->v.a.et != GT_I32 || cr->v.a.n <= (uint64_t)m->L[m->n_layer - 1].src + 1) {
        fprintf(stderr, "%s: no nextn layer\n", path); return -1;
    }
    int il = m->n_layer, fi = m->L[il - 1].src + 1;   // fi: its GGUF block, after the file's last (METALMOE_LOOP)
    int32_t c; memcpy(&c, cr->v.a.p + 4 * fi, 4);
    need(c >= 0 && c <= 64 && (c == 0 || 4 % c == 0), "nextn compress ratio");
    m->L[il] = (layer){ .compress = c, .src = fi };
    load_layer(m, il);
    int64_t E = m->n_embd, HD = E * m->hc;
    m->mtp_eh = shaped(getl(m, fi, "nextn.eh_proj.weight", 1), "nextn.eh_proj.weight", 2 * E, E, 1);
    m->mtp_enorm = shaped(getl(m, fi, "nextn.enorm.weight", 1), "nextn.enorm.weight", E, 1, 1);
    m->mtp_hnorm = shaped(getl(m, fi, "nextn.hnorm.weight", 1), "nextn.hnorm.weight", HD, 1, 1);
    m->mtp_head_norm = shaped(getl(m, fi, "nextn.hc_head_norm.weight", 1), "nextn.hc_head_norm.weight", HD, 1, 1);
    m->mtp_head_down = shaped(getl(m, fi, "nextn.hc_head_down.weight", 1), "nextn.hc_head_down.weight", HD, m->hc_lr, 1);
    m->mtp_head_up = shaped(getl(m, fi, "nextn.hc_head_up.weight", 1), "nextn.hc_head_up.weight", m->hc_lr, HD, 1);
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

const tokenizer *metalmoe_tok(const metalmoe *m) { return m->tok; }
int metalmoe_n_vocab(const metalmoe *m) { return m->n_vocab; }
int metalmoe_n_past(const metalmoe *m) { return m->n_past; }

void metalmoe_reset(metalmoe *m) {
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
static void hc_mix(metalmoe *m, const float *x, const W *wn, const W *wdown_inject, const W *wup, float *out, float *inject) {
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

static void hc_combine(metalmoe *m, float *res, const float *blk, const float *inject) {
    int E = m->n_embd;
    for (int s = 0; s < m->hc; s++) {
        float w = 2.0f * sigm(inject[s]);
        for (int i = 0; i < E; i++) res[s * E + i] += blk[i] * w;
    }
}

// ---------------------------------------------------------------- PLE n-gram embedding
void ple_rows(const metalmoe *m, int pos, uint64_t *rows) {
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

void ple_head(const metalmoe *m, uint64_t row, float *out) {
    int D = m->ple_head_dim;
    dequant_row(m->ple_table.type, (const uint8_t *)m->ple_table.d + row * row_bytes(m->ple_table.type, D), out, D);
}

void ple_gather(metalmoe *m, int pos, float *emb) {
    uint64_t rows[32];
    ple_rows(m, pos, rows);
    for (int h = 0; h < m->ple_n_heads; h++) ple_head(m, rows[h], emb + h * m->ple_head_dim);
}

static void ple(metalmoe *m, layer *l, float *res) {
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
static void linear_attn(metalmoe *m, int il, const float *x, float *out) {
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

static int cmp_desc(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return (x < y) - (x > y); }

// QSA indexer, as the GPU: cache the raw key; when a pool completes, its key is the mean of the raw keys, RMS-normed,
// roped at its first cell. A token that sees more than top_pools complete pools scores them by sum_h relu(q_h . key_j) / sqrt(D)
// and attends the top ones (ties: first in pool order) plus its incomplete tail. Returns 1 with the bitmap in sel, else dense.
static int indexer(metalmoe *m, int il, const float *x, uint32_t **sel) {
    layer *l = &m->L[il];
    int D = m->idx_dim, NH = m->idx_n_head, kp = l->compress, pos = m->n_past, top = m->idx_top_k / kp, nv = (pos + 1) / kp;
    float w[256], *kr = m->ikr[il];
    mv(&l->idx_k, x, kr + (size_t)(pos % kp) * D);
    if ((pos + 1) % kp == 0) {   // pool nv - 1 complete
        float *k = m->ikp[il] + (size_t)(nv - 1) * D;
        for (int i = 0; i < D; i++) { float s = 0; for (int t = 0; t < kp; t++) s += kr[t * D + i]; k[i] = s / kp; }
        wvec(&l->idx_kn, w, D); rmsnorm(k, k, w, D, m->eps); rope(k, (nv - 1) * kp, m->n_rot, m->rope_base);
    }
    if (nv <= top) return 0;
    float *q = falloc((size_t)NH * D), scale = 1.0f / sqrtf((float)D);
    mv(&l->idx_q, x, q); wvec(&l->idx_qn, w, D);
    for (int h = 0; h < NH; h++) { rmsnorm(q + h * D, q + h * D, w, D, m->eps); rope(q + h * D, pos, m->n_rot, m->rope_base); }
    uint64_t *key = malloc(sizeof *key * nv);   // score bits (>= 0, so they order like the values), then pool order
    if (!key) { fprintf(stderr, "oom\n"); exit(1); }
    for (int j = 0; j < nv; j++) {
        const float *k = m->ikp[il] + (size_t)j * D; float tot = 0;
        for (int h = 0; h < NH; h++) { float d = 0; for (int i = 0; i < D; i++) d += q[h * D + i] * k[i]; tot += fmaxf(d, 0); }
        float s = tot * scale; uint32_t b; memcpy(&b, &s, 4);
        key[j] = (uint64_t)b << 32 | (uint32_t)(0xffffffffu - j);
    }
    qsort(key, nv, sizeof *key, cmp_desc);
    *sel = calloc((nv + 31) / 32, 4);
    for (int i = 0; i < top; i++) { uint32_t j = 0xffffffffu - (uint32_t)key[i]; (*sel)[j >> 5] |= 1u << (j & 31); }
    free(q); free(key);
    return 1;
}

// causal attention over the keys the QSA indexer keeps (all of them while the token sees <= top_pools pools)
static void full_attn(metalmoe *m, int il, const float *x, float *out) {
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
    int n = pos + 1, kp = l->compress, nv = kp ? n / kp : 0;
    uint32_t *sel = NULL;
    if (kp > 0) indexer(m, il, x, &sel);
    const uint32_t *bits = sel;   // blocks capture pointers
    dispatch_apply(NH, DISPATCH_APPLY_AUTO, ^(size_t h) {
        int kh = (int)h / (NH / NKV);
        float *sc = falloc(n), mx = -INFINITY, sum = 0;
        for (int t = 0; t < n; t++) {
            if (bits && t / kp < nv && !(bits[t / kp / 32] >> (t / kp % 32) & 1)) { sc[t] = -INFINITY; continue; }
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
    free(qf); free(q); free(gate); free(att); free(sel);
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

static void moe(metalmoe *m, int il, const float *x, float *out) {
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
    float next = 0;   // margin to the best expert left out
    for (int e = 0; e < NE; e++) { int u = 0; for (int j = 0; j < K; j++) u |= sel[j] == e; if (!u && lg[e] > next) next = lg[e]; }
    m->rmargin[m->n_past] = fminf(m->rmargin[m->n_past], wsel[K - 1] - next);
    for (int k = 0; k < K; k++) m->route[m->n_past] ^= route_hash(il, sel[k]);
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

// METALMOE_ABLATE: y -= s B (Bᵀ y)
static void ablate(const metalmoe *m, int il, float *y) {
    const float *B = m->abl[il]; int E = m->n_embd, k = m->abl_k;
    if (!B) return;
    float c[8] = {0};
    for (int i = 0; i < E; i++) for (int j = 0; j < k; j++) c[j] += B[i * k + j] * y[i];
    for (int i = 0; i < E; i++) for (int j = 0; j < k; j++) y[i] -= m->abl_s[il] * c[j] * B[i * k + j];
}

// ---------------------------------------------------------------- forward
float *metalmoe_step(metalmoe *m, int32_t token) {
    if (m->n_past >= m->n_ctx || token < 0 || token >= m->n_vocab) return NULL;
    int E = m->n_embd, H = m->hc;
    m->tokens[m->n_past] = token;
    m->rmargin[m->n_past] = INFINITY; m->route[m->n_past] = 0;
    float *res = falloc((size_t)H * E), *cur = falloc(E), *blk = falloc(E), inject[16];
    dequant_row(m->tok_embd.type, (const uint8_t *)m->tok_embd.d + (size_t)token * row_bytes(m->tok_embd.type, E), cur, E);
    for (int s = 0; s < H; s++) memcpy(res + s * E, cur, E * sizeof(float));

    for (int il = 0; il < m->n_layer; il++) {
        layer *l = &m->L[il];
        if (l->ple) ple(m, l, res);
        hc_mix(m, res, &l->hc_attn_norm, &l->hc_attn_down_inject, &l->hc_attn_up, cur, inject);
        if (l->recurrent) linear_attn(m, il, cur, blk); else full_attn(m, il, cur, blk);
        ablate(m, il, blk);
        hc_combine(m, res, blk, inject);
        hc_mix(m, res, &l->hc_ffn_norm, &l->hc_ffn_down_inject, &l->hc_ffn_up, cur, inject);
        moe(m, il, cur, blk);
        ablate(m, il, blk);
        hc_combine(m, res, blk, inject);
    }
    hc_mix(m, res, &m->out_hc_norm, &m->out_hc_down, &m->out_hc_up, cur, NULL);
    mv(&m->output, cur, m->logits);
    m->n_past++;
    free(res); free(cur); free(blk);
    return m->logits;
}

// test hook: the CPU and GPU paths keep separate state but share the token history and n_past
void metalmoe_set_n_past(metalmoe *m, int n) { m->n_past = n; }

float metalmoe_router_margin(const metalmoe *m, int pos, uint32_t *route) {
    int in = pos >= 0 && pos < m->n_ctx;
    if (route) *route = in ? m->route[pos] : 0;
    return in ? m->rmargin[pos] : INFINITY;
}

// the largest of x[n]
static float vmax(const float *x, int n) {
    float32x4_t a = vdupq_n_f32(-INFINITY), b = a, c = a, d = a;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        a = vmaxnmq_f32(a, vld1q_f32(x + i)); b = vmaxnmq_f32(b, vld1q_f32(x + i + 4));
        c = vmaxnmq_f32(c, vld1q_f32(x + i + 8)); d = vmaxnmq_f32(d, vld1q_f32(x + i + 12));
    }
    float m = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(a, b), vmaxnmq_f32(c, d)));
    for (; i < n; i++) m = fmaxf(m, x[i]);
    return m;
}
// The vocabulary is read in blocks of SB: few hold a value that matters, their largest tells which
#define SB 64
static int sb_end(int i, int n) { return i + SB < n ? i + SB : n; }
// the k largest of x[n] into top, in descending order (k <= n)
static void largest(const float *x, int n, float *top, int k) {
    int m = 0;
    for (int i = 0; i < n; i += SB) {
        int e = sb_end(i, n);
        if (m == k && !(vmax(x + i, e - i) > top[k - 1])) continue;
        for (int j = i; j < e; j++) {
            if (m == k && !(x[j] > top[k - 1])) continue;
            int a = 0, b = m;
            while (a < b) { int c = (a + b) / 2; if (top[c] >= x[j]) a = c + 1; else b = c; }
            m += m < k;
            memmove(top + a + 1, top + a, (m - 1 - a) * sizeof *top);
            top[a] = x[j];
        }
    }
}

int32_t metalmoe_sample(const float *x, int n, float temp, float min_p, int top_k, float top_p, uint64_t seed, int pos) {
    float it = temp > 0 ? 1.0f / temp : 0, bv = -INFINITY, lo = -INFINITY; int b = 0;
    if (it > 0 && min_p > 0) lo = vmax(x, n) * it + logf(min_p);   // as argmax_row: the largest logit, then the cut
    int kk = top_k > 0 && top_k < n ? top_k : n;
    if (!(top_p > 0)) top_p = 1;
    if (top_p < 1 && kk > TOPP_MAX) kk = TOPP_MAX;
    if (it > 0 && kk > TOPP_MAX && kk < n) {   // so no top-p: the kk-th largest by radix select
        uint32_t pre = 0, mask = 0, k = (uint32_t)kk, *key = malloc(sizeof *key * n);
        for (int i = 0; i < n; i++) { uint32_t u; memcpy(&u, &x[i], 4); key[i] = fkey(u); }
        for (int s = 24; s >= 0; s -= 8) {
            uint32_t hist[256] = { 0 }, d = 255;
            for (int i = 0; i < n; i++) if ((key[i] & mask) == pre) hist[(key[i] >> s) & 255]++;
            while (hist[d] < k && d > 0) k -= hist[d--];
            pre |= d << s; mask |= 255u << s;
        }
        uint32_t tb = fkey_inv(pre); float t; memcpy(&t, &tb, 4);
        lo = fmaxf(lo, t * it);
        free(key);
    } else if (it > 0 && (kk < n || top_p < 1)) {   // as argmax_row: the kk largest, then top-p over them
        float top[TOPP_MAX];
        largest(x, n, top, kk);
        float y = top[kk - 1] * it;
        if (top_p < 1) {
            float y0 = top[0] * it, z = 0, c = 0;
            for (int i = 0; i < kk; i++) z += exp_p(top[i] * it - y0);
            for (int i = 0; i < kk; i++) { y = top[i] * it; c += exp_p(y - y0); if (c >= top_p * z) break; }
        }
        lo = fmaxf(lo, y);
    }
    for (int i = 0; i < n; i += SB) {   // as argmax_row: the first of the largest
        int e = sb_end(i, n);
        float m = vmax(x + i, e - i);
        if (it > 0 ? m * it < lo : !(m > bv)) continue;
        for (int j = i; j < e; j++) {
            float v = x[j];
            if (it > 0) { v *= it; if (v < lo) continue; v += gumbel_noise((uint32_t)seed, (uint32_t)(seed >> 32), (uint32_t)pos, (uint32_t)j); }
            if (v > bv) bv = v, b = j;
        }
    }
    return b;
}
