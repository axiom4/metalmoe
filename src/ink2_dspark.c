// DSpark drafter of Inkling 2, CPU reference. Reference: llama.cpp src/models/dflash.cpp and dspark.cpp, its converter
// conversion/inkling2.py, and the mtp_config of Inkling-2-Mini's config.json.
//
// Context: for every position the target evaluated, each of the 3 draft layers mixes the target's taps (the residual
// input of visits 5, 23 and 41, and the final normed output) by softmax(fuse_weight[layer]), RMS-norms them and stores
// K (per-head norm, RoPE) and V. The Markov state of the position mixes them by the last row of fuse_weight.
// Draft: the block [norm(embed(anchor)), mask × 7] at positions pos..pos+7 runs 3 dense layers (GQA 24/8, per-head
// q/k norm, NeoX RoPE 1e6, attention over the context and the whole block, non-causal; layers 0 and 2 see the 1024
// positions before the anchor), then the norm. Row i predicts the token at pos + i: a gated RNN over the rows mixes the
// previous token, the row and the Markov state of pos - 1 into a bias that hidden_out adds to the row before the
// target's output head (soft-capped at 30); the argmax feeds the next row.
#include "ink2_dspark.h"
#include "inkling2_internal.h"
#include "json.h"
#include "quant.h"
#include "metalmoe.h"
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define NL 3
#define BLK DS_BLK
#define RANK DS_RANK
#define ACC0 0.7f     // share of right drafts expected before any is checked
#define PAUSE 128     // plain steps after drafts that did not pay, see drafts()
static const int TAPS[4] = { 5, 23, 41, 48 };   // mtp_config.target_layer_ids: visit counts, 48 = the final norm output

static void *xcalloc(size_t n) { void *p = calloc(n, 1); if (!p) { fprintf(stderr, "dspark: out of memory\n"); exit(1); } return p; }
static float *falloc(size_t n) { return xcalloc(n * sizeof(float)); }

// a bf16 tensor of the given shape (torch order: [out, in] is ne0 = in, ne1 = out)
static int view(ink2_dspark *d, const jv *h, const uint8_t *data, size_t dn, const char *name, int64_t out, int64_t in, W *w) {
    const jv *t = jget(h, name);
    const char *dt = t ? jgets(t, "dtype") : NULL;
    const jv *sh = t ? jget(t, "shape") : NULL, *of = t ? jget(t, "data_offsets") : NULL;
    if (!dt || strcmp(dt, "BF16") || !sh || !of || of->n != 2) { fprintf(stderr, "dspark: tensor %s missing or not bf16\n", name); return -1; }
    int64_t s0 = sh->n > 0 ? atoll(sh->a[0].s) : 1, s1 = sh->n > 1 ? atoll(sh->a[1].s) : 1;
    if (sh->n > 2 || (sh->n == 1 ? s0 != in * out : s0 != out || s1 != in)) { fprintf(stderr, "dspark: %s has the wrong shape\n", name); return -1; }
    uint64_t a = strtoull(of->a[0].s, NULL, 10), b = strtoull(of->a[1].s, NULL, 10);
    if (a > b || b > dn || b - a != (uint64_t)(in * out * 2)) { fprintf(stderr, "dspark: %s: bad offsets\n", name); return -1; }
    *w = (W){ data + a, 30, in, out, 1 };
    (void)d;
    return 0;
}
static float *vecf(const W *w) { float *y = falloc(w->ne0 * w->ne1); dequant_row(w->type, w->d, y, w->ne0 * w->ne1); return y; }

ink2_dspark *ink2_dspark_load(ink2 *m, const char *path) {
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || st.st_size < 8) { perror(path); if (fd >= 0) close(fd); return NULL; }
    const uint8_t *map = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) { perror(path); return NULL; }
    uint64_t hn; memcpy(&hn, map, 8);
    jv h;
    if (hn > (uint64_t)st.st_size - 8 || jparse_all((const char *)map + 8, hn, &h) || h.t != J_OBJ) {
        fprintf(stderr, "%s: not a safetensors file\n", path); munmap((void *)map, st.st_size); return NULL;
    }
    ink2_dspark *d = xcalloc(sizeof *d);
    d->m = m; d->map = map; d->map_n = st.st_size;
    d->E = m->E; d->H = m->n_head; d->KV = 8; d->D = 128; d->FF = 9216;
    const uint8_t *data = map + 8 + hn; size_t dn = st.st_size - 8 - hn;
    int E = d->E, QD = d->H * d->D, KD = d->KV * d->D, bad = 0;
    W t;
    char n[96];
#define V(name, o, i, w) (bad |= view(d, &h, data, dn, name, o, i, w))
    for (int l = 0; l < NL; l++) {
#define LN(s) (snprintf(n, sizeof n, "layers.%d.%s", l, s), n)
        V(LN("self_attn.q_proj.weight"), QD, E, &d->q[l]); V(LN("self_attn.k_proj.weight"), KD, E, &d->k[l]);
        V(LN("self_attn.v_proj.weight"), KD, E, &d->v[l]); V(LN("self_attn.o_proj.weight"), E, QD, &d->o[l]);
        V(LN("self_attn.k_proj_ctx.weight"), KD, E, &d->kc[l]); V(LN("self_attn.v_proj_ctx.weight"), KD, E, &d->vc[l]);
        V(LN("mlp.gate_proj.weight"), d->FF, E, &d->gate[l]); V(LN("mlp.up_proj.weight"), d->FF, E, &d->up[l]);
        V(LN("mlp.down_proj.weight"), E, d->FF, &d->down[l]);
        if (!V(LN("self_attn.q_norm.weight"), 1, d->D, &t)) d->qn[l] = vecf(&t);
        if (!V(LN("self_attn.k_norm.weight"), 1, d->D, &t)) d->kn[l] = vecf(&t);
        if (!V(LN("self_attn.k_norm_ctx.weight"), 1, d->D, &t)) d->kcn[l] = vecf(&t);
        if (!V(LN("input_layernorm.weight"), 1, E, &t)) d->in_norm[l] = vecf(&t);
        if (!V(LN("post_attention_layernorm.weight"), 1, E, &t)) d->post_norm[l] = vecf(&t);
        if (!V(LN("dflare_norm.weight"), 1, E, &t)) d->dflare[l] = vecf(&t);
#undef LN
    }
    if (!V("norm.weight", 1, E, &t)) d->norm = vecf(&t);
    if (!V("mask_embed", 1, E, &t)) d->mask = vecf(&t);
    if (!V("markov_head.dflare_norm.weight", 1, E, &t)) d->mk_norm = vecf(&t);
    if (!V("markov_head.hidden_out.bias", 1, E, &t)) d->ho_b = vecf(&t);
    if (!V("markov_head.rnn_proj.bias", 1, 3 * RANK, &t)) d->rnn_b = vecf(&t);
    V("markov_head.hidden_out.weight", E, RANK, &d->ho);
    V("markov_head.markov_w1.weight", m->n_vocab_pad, RANK, &d->w1);
    V("markov_head.rnn_proj.weight", 3 * RANK, 2 * RANK + 2 * E, &d->rnn);
    if (!V("fuse_weight", NL + 1, 4, &t)) {
        float *f = vecf(&t);
        for (int r = 0; r <= NL; r++) {   // softmax over the taps
            float mx = -INFINITY, s = 0;
            for (int k = 0; k < 4; k++) mx = fmaxf(mx, f[r * 4 + k]);
            for (int k = 0; k < 4; k++) s += d->mix[r][k] = expf(f[r * 4 + k] - mx);
            for (int k = 0; k < 4; k++) d->mix[r][k] /= s;
        }
        free(f);
    }
#undef V
    jfree(&h);
    if (bad) { fprintf(stderr, "%s: not the Inkling 2 DSpark drafter\n", path); return NULL; }   // shortcut: leaks on this error path
    d->tok_norm = falloc(E); dequant_row(m->tok_norm.type, m->tok_norm.d, d->tok_norm, E);
    d->n_ctx = m->n_ctx;
    const char *nd = getenv("INK2_DRAFT");
    d->fixed = nd && atoi(nd) >= 1 && atoi(nd) <= INK2_DSPARK_MAX;
    d->n_draft = d->fixed ? atoi(nd) : 3;   // more never pay, see drafts()
    d->acc = ACC0;
    m->n_taps = 4; memcpy(m->tap_ids, TAPS, sizeof TAPS);
    if (m->gpu) return ink2_dspark_gpu_init(d) ? NULL : d;   // shortcut: leaks d on this error path
    for (int l = 0; l < NL; l++) { d->K[l] = falloc((size_t)d->n_ctx * KD); d->V[l] = falloc((size_t)d->n_ctx * KD); }
    d->frnn = falloc((size_t)d->n_ctx * E);
    m->taps = falloc(4 * (size_t)E);
    return d;
}

static void rms(float *y, const float *x, const float *g, int n) {
    double ss = 0; for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float k = 1.0f / sqrtf((float)(ss / n) + 1e-6f);
    for (int i = 0; i < n; i++) y[i] = x[i] * k * (g ? g[i] : 1.0f);
}
static void rope(float *x, int D, int pos) {   // NeoX: pairs (i, i + D/2)
    for (int i = 0; i < D / 2; i++) {
        float th = pos * powf(1e6f, -2.0f * i / D), c = cosf(th), s = sinf(th), a = x[i], b = x[i + D / 2];
        x[i] = a * c - b * s; x[i + D / 2] = a * s + b * c;
    }
}
static void mv(const W *w, const float *x, float *y) { matvec(w->type, w->d, x, y, w->ne0, w->ne1); }
static float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
static void mixed(const ink2_dspark *d, int r, float *y) {   // softmax-weighted taps of row r of fuse_weight
    const float *t = d->m->taps;
    for (int i = 0; i < d->E; i++) { float s = 0; for (int k = 0; k < 4; k++) s += d->mix[r][k] * t[(size_t)k * d->E + i]; y[i] = s; }
}

void ink2_dspark_ctx(ink2_dspark *d, int pos) {
    if (d->m->gpu || pos < 0 || pos >= d->n_ctx) return;
    int E = d->E, KD = d->KV * d->D;
    float *x = falloc(E);
    for (int l = 0; l < NL; l++) {
        mixed(d, l, x); rms(x, x, d->dflare[l], E);
        float *k = d->K[l] + (size_t)pos * KD, *v = d->V[l] + (size_t)pos * KD;
        mv(&d->kc[l], x, k); mv(&d->vc[l], x, v);
        for (int h = 0; h < d->KV; h++) { rms(k + h * d->D, k + h * d->D, d->kcn[l], d->D); rope(k + h * d->D, d->D, pos); }
    }
    mixed(d, NL, x); rms(d->frnn + (size_t)pos * E, x, d->mk_norm, E);
    free(x);
}

int ink2_dspark_draft(ink2_dspark *d, int32_t anchor, int pos, int n, int32_t *out) {
    ink2 *m = d->m;
    if (n > INK2_DSPARK_MAX) n = INK2_DSPARK_MAX;
    if (pos <= 0 || pos + BLK > d->n_ctx || n <= 0 || anchor < 0 || anchor >= m->n_vocab) return 0;
    if (m->gpu) return ink2_dspark_gpu_draft(d, anchor, pos, n, out);
    int E = d->E, H = d->H, KV = d->KV, D = d->D, QD = H * D, KD = KV * D, FF = d->FF;
    float *X = falloc((size_t)BLK * E), *x = falloc(E), *q = falloc((size_t)BLK * QD), *kb = falloc((size_t)BLK * KD);
    float *vb = falloc((size_t)BLK * KD), *att = falloc(QD), *a = falloc(E), *g = falloc(FF), *u = falloc(FF);
    dequant_row(m->tok_embd.type, (const uint8_t *)m->tok_embd.d + (size_t)anchor * row_bytes(m->tok_embd.type, E), X, E);
    rms(X, X, d->tok_norm, E);
    for (int r = 1; r < BLK; r++) memcpy(X + (size_t)r * E, d->mask, sizeof(float) * E);
    float *sc = falloc((size_t)pos + BLK), scale = 1.0f / sqrtf((float)D);
    for (int l = 0; l < NL; l++) {
        for (int r = 0; r < BLK; r++) {
            rms(x, X + (size_t)r * E, d->in_norm[l], E);
            float *qr = q + (size_t)r * QD, *kr = kb + (size_t)r * KD;
            mv(&d->q[l], x, qr); mv(&d->k[l], x, kr); mv(&d->v[l], x, vb + (size_t)r * KD);
            for (int h = 0; h < H; h++) { rms(qr + h * D, qr + h * D, d->qn[l], D); rope(qr + h * D, D, pos + r); }
            for (int h = 0; h < KV; h++) { rms(kr + h * D, kr + h * D, d->kn[l], D); rope(kr + h * D, D, pos + r); }
        }
        int lo = l != 1 && pos > 1024 ? pos - 1024 : 0, nc = pos - lo;   // layers 0 and 2: a 1024-position window
        for (int r = 0; r < BLK; r++) {
            for (int h = 0; h < H; h++) {
                int gk = h / (H / KV);
                const float *qh = q + (size_t)r * QD + h * D;
                float mx = -INFINITY;
                for (int j = 0; j < nc + BLK; j++) {
                    const float *kp = j < nc ? d->K[l] + (size_t)(lo + j) * KD + gk * D : kb + (size_t)(j - nc) * KD + gk * D;
                    float s = 0; for (int i = 0; i < D; i++) s += qh[i] * kp[i];
                    sc[j] = s * scale; if (sc[j] > mx) mx = sc[j];
                }
                float sum = 0; for (int j = 0; j < nc + BLK; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
                float *o = att + h * D;
                memset(o, 0, sizeof(float) * D);
                for (int j = 0; j < nc + BLK; j++) {
                    const float *vp = j < nc ? d->V[l] + (size_t)(lo + j) * KD + gk * D : vb + (size_t)(j - nc) * KD + gk * D;
                    float p = sc[j] / sum; for (int i = 0; i < D; i++) o[i] += p * vp[i];
                }
            }
            mv(&d->o[l], att, a);
            float *xr = X + (size_t)r * E;
            for (int i = 0; i < E; i++) xr[i] += a[i];
        }
        for (int r = 0; r < BLK; r++) {
            float *xr = X + (size_t)r * E;
            rms(x, xr, d->post_norm[l], E);
            mv(&d->gate[l], x, g); mv(&d->up[l], x, u);
            for (int i = 0; i < FF; i++) g[i] = g[i] * sigm(g[i]) * u[i];
            mv(&d->down[l], g, a);
            for (int i = 0; i < E; i++) xr[i] += a[i];
        }
    }
    // the Markov head over rows 1..n
    float state[RANK] = {0}, joint[2 * RANK + 4608], c[3 * RANK], w1p[RANK], mk[RANK];
    float *hb = falloc(E), *z = falloc(E), *logits = falloc(m->n_vocab_pad);
    const float *f = d->frnn + (size_t)(pos - 1) * E;
    int32_t prev = anchor;
    for (int r = 1; r <= n; r++) {
        rms(x, X + (size_t)r * E, d->norm, E);
        dequant_row(30, (const uint8_t *)d->w1.d + (size_t)prev * RANK * 2, w1p, RANK);
        memcpy(joint, state, sizeof state); memcpy(joint + RANK, w1p, sizeof w1p);
        memcpy(joint + 2 * RANK, x, sizeof(float) * E); memcpy(joint + 2 * RANK + E, f, sizeof(float) * E);
        mv(&d->rnn, joint, c);
        for (int i = 0; i < 3 * RANK; i++) c[i] += d->rnn_b[i];
        for (int i = 0; i < RANK; i++) {
            float gt = sigm(c[i]), cand = tanhf(c[RANK + i]);
            state[i] = cand + gt * (state[i] - cand); mk[i] = tanhf(c[2 * RANK + i]);
        }
        mv(&d->ho, mk, hb);
        for (int i = 0; i < E; i++) z[i] = x[i] + hb[i] + d->ho_b[i];
        mv(&m->output, z, logits);
        int best = 0;
        for (int i = 1; i < m->n_vocab; i++) if (logits[i] > logits[best]) best = i;   // the soft cap keeps the order
        out[r - 1] = prev = best;
    }
    free(X); free(x); free(q); free(kb); free(vb); free(att); free(a); free(g); free(u); free(sc); free(hb); free(z); free(logits);
    return n;
}

// the target's pick at pos from raw logits, as plain decoding makes it: metalmoe_sample on the soft-capped logits
// (greedy too: the cap can tie distinct logits, the lowest index wins)
static int32_t pick(ink2_dspark *d, const float *lg, int pos, float *buf) {
    ink2 *m = d->m;
    for (int i = 0; i < m->n_vocab; i++) buf[i] = m->softcap > 0 ? m->softcap * tanhf(lg[i] / m->softcap) : lg[i];
    return metalmoe_sample(buf, m->n_vocab, d->temp, d->min_p, d->top_k, d->top_p, d->seed, pos);
}

// How many drafts to try: the number that gives the most tokens for its time, if each is right with probability acc. A step with n
// drafts takes about 1.1 + 0.5 n plain ones (M5 Max; each reads its own experts), so 60% must be right: on code about 80% are, on
// English prose 50%, on Italian 20%. When none pays, PAUSE plain steps and another try.
static int drafts(ink2_dspark *d) {
    if (d->fixed) return d->n_draft;
    if (d->pause) { d->pause--; return 0; }
    int best = 0; float top = 1, sum = 1, q = 1;
    for (int n = 1; n <= d->n_draft; n++) {
        sum += q *= d->acc;
        float gain = sum / (1.1f + 0.5f * n);
        if (gain > top) top = gain, best = n;
    }
    if (!best) d->pause = PAUSE, d->acc = ACC0;
    return best;
}
int ink2_spec_next(ink2_dspark *d, int32_t tok, int32_t out[INK2_DSPARK_MAX + 1]) {
    ink2 *m = d->m;
    int P = m->n_past, n = drafts(d);
    if (n > m->n_ctx - P - 1) n = m->n_ctx - P - 1;
    int32_t seq[BLK] = { tok };
    n = n > 0 ? ink2_dspark_draft(d, tok, P, n, seq + 1) : 0;
    const float *lg = ink2_verify_gpu(m, seq, n + 1);
    if (!lg) return -1;
    float *buf = falloc(m->n_vocab);
    int k = 0;
    do { out[k] = pick(d, lg + (size_t)k * m->n_vocab_pad, P + k + 1, buf); k++; } while (k <= n && out[k - 1] == seq[k]);
    free(buf);
    ink2_gpu_keep(m, P + k);
    for (int i = 0; i < k && i < n; i++) d->acc += ((i < k - 1) - d->acc) / 16;   // the drafts checked: the wrong one is the last
    d->n_steps++; d->n_tok += k;
    return k;
}
void ink2_dspark_sampling(ink2_dspark *d, float temp, float min_p, int top_k, float top_p, uint64_t seed) {
    d->temp = temp; d->min_p = min_p; d->top_k = top_k; d->top_p = top_p; d->seed = seed;
    d->acc = ACC0; d->pause = 0;   // another text
}
void ink2_dspark_stats(const ink2_dspark *d, long *steps, long *tokens) { *steps = d->n_steps; *tokens = d->n_tok; }
