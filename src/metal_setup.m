// Metal setup for Qwen4-35B-A3B: compile the kernels, wrap the weights, allocate scratch and state.
// Weights are not copied: Metal buffers wrap the GGUF mmap (no-copy). The PLE table (11 GB) stays CPU-side.
#include "metal_gpu.h"
#include "vit.h"
#include "quant.h"
#include "kernels_src.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHUNK_MAX (16ULL << 30)

static kpipe mkpipe(gpu *g, id<MTLLibrary> lib, const char *name) {
    NSError *err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    kpipe p = f ? [g->dev newComputePipelineStateWithFunction:f error:&err] : nil;
    if (!p) { fprintf(stderr, "pipeline %s: %s\n", name, err ? err.localizedDescription.UTF8String : "missing"); exit(1); }
    return p;
}

int load_pipelines(gpu *g) {
    NSError *err = nil;
    NSString *src = [[NSString alloc] initWithBytes:kernels_metal length:kernels_metal_len encoding:NSUTF8StringEncoding];
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.languageVersion = MTLLanguageVersion4_0;   // matmul2d tensor ops
    id<MTLLibrary> lib = [g->dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) { fprintf(stderr, "metal compile: %s\n", err.localizedDescription.UTF8String); return -1; }
#define X(name) g->name = mkpipe(g, lib, #name);
    PIPELINES(X)
#undef X
    static const char *wt[WT_N] = { "q8_0", "q4_K", "bf16", "f32", "q3_K", "q5_K", "q6_K", "q2_K", "nvfp4", "mxfp4" };
    for (int i = 0; i < WT_N; i++) {
        char nm[32];
        snprintf(nm, sizeof nm, "mv_%s", wt[i]);    g->mv[i] = mkpipe(g, lib, nm);
        snprintf(nm, sizeof nm, "mv8_%s", wt[i]);   g->mv8[i] = mkpipe(g, lib, nm);
        snprintf(nm, sizeof nm, "mvg_%s", wt[i]);   g->mvg[i] = mkpipe(g, lib, nm);
        snprintf(nm, sizeof nm, "mm_%s", wt[i]);    g->mm[i] = mkpipe(g, lib, nm);
        snprintf(nm, sizeof nm, "mh64_%s", wt[i]);  g->mh64[i] = mkpipe(g, lib, nm);
        snprintf(nm, sizeof nm, "mh128_%s", wt[i]); g->mh128[i] = mkpipe(g, lib, nm);
    }
    const char *mm = getenv("METALMOE_MM");
    g->tensor_mm = !(mm && !strcmp(mm, "simd"));
    const char *kv = getenv("METALMOE_KV");
    g->kv_q8 = kv && !strcmp(kv, "q8");
    return 0;
}

static int cmp_tensor_off(const void *a, const void *b) {
    const gtensor *x = *(const gtensor *const *)a, *y = *(const gtensor *const *)b;
    return x->off < y->off ? -1 : x->off > y->off;
}

// Wrap the mmap ranges that hold tensors ts[n] of f in no-copy buffers of at most CHUNK_MAX; a gap over 256 MB (the
// PLE table) splits a chunk.
void map_tensors(gpu *g, gguf *f, const gtensor **ts, int n) {
    qsort(ts, n, sizeof *ts, cmp_tensor_off);
    int i = 0;
    while (i < n) {
        uint64_t start = ts[i]->off & ~(PAGE - 1), end = ts[i]->off + gguf_tensor_nbytes(ts[i]);
        int j = i + 1;
        while (j < n) {
            uint64_t e = ts[j]->off + gguf_tensor_nbytes(ts[j]);
            if (ts[j]->off - end > (256ULL << 20) || e - start > CHUNK_MAX) break;
            if (e > end) end = e;
            j++;
        }
        end = (end + PAGE - 1) & ~(PAGE - 1);
        if (g->nch == (int)(sizeof g->ch / sizeof *g->ch)) { fprintf(stderr, "the weights lie in more than %d separate ranges\n", g->nch); exit(1); }
        wchunk *c = &g->ch[g->nch++];
        c->base = f->map + start; c->len = end - start;
        c->buf = [g->dev newBufferWithBytesNoCopy:(void *)c->base length:c->len options:MTLResourceStorageModeShared deallocator:nil];
        if (!c->buf) { fprintf(stderr, "no-copy buffer failed (%zu MB)\n", c->len >> 20); exit(1); }
        i = j;
    }
}
static void map_weights(gpu *g, metalmoe *m) {
    for (int s = 0; s < m->n_shards; s++) {
        gguf *f = &m->shard[s];
        const gtensor **ts = malloc(f->n_tensors * sizeof *ts); int n = 0;
        for (uint64_t i = 0; i < f->n_tensors; i++)
            if (f->t[i].data != m->ple_table.d && !(ecache_bytes() && ecache_is_expert(m, f->t[i].data))) ts[n++] = &f->t[i];
        map_tensors(g, f, ts, n);
        free(ts);
    }
}

// METALMOE_SHADOW=file: the routed experts of a lower-bit copy of the model (same shapes, any type with GPU matmuls),
// mapped whole, for the expert cache's misses. Off without the cache.
static void map_shadow(gpu *g, metalmoe *m) {
    const char *path = getenv("METALMOE_SHADOW");
    if (!path || !ecache_bytes()) return;
    if (!strcmp(path, "self")) {   // the model's own experts: output must match the plain cache (ecache_test)
        for (int s = 0; s < m->n_shards; s++) {
            gguf *f = &m->shard[s];
            const gtensor **ts = malloc(f->n_tensors * sizeof *ts); int n = 0;
            for (uint64_t i = 0; i < f->n_tensors; i++) if (ecache_is_expert(m, f->t[i].data)) ts[n++] = &f->t[i];
            map_tensors(g, f, ts, n);
            free(ts);
        }
        for (int il = 0; il < m->n_layer; il++) { g->sw[il][0] = m->L[il].gate_exps; g->sw[il][1] = m->L[il].up_exps; g->sw[il][2] = m->L[il].down_exps; }
        g->shadow = 1;
        fprintf(stderr, "shadow experts: the model's own\n");
        return;
    }
    if (gguf_open(&g->shf, path)) { fprintf(stderr, "cannot open shadow %s\n", path); exit(1); }
    const gtensor *ts[3 * MAX_LAYERS]; int n = 0;
    static const char *nm[3] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
    for (int il = 0; il < m->n_layer; il++) {
        const W *mw[3] = { &m->L[il].gate_exps, &m->L[il].up_exps, &m->L[il].down_exps };
        for (int k = 0; k < 3; k++) {
            char name[96]; snprintf(name, sizeof name, "blk.%d.%s.weight", m->L[il].src, nm[k]);
            const gtensor *t = gguf_tensor(&g->shf, name);
            if (!t || t->ne[0] != (uint64_t)mw[k]->ne0 || t->ne[1] != (uint64_t)mw[k]->ne1 || t->ne[2] != (uint64_t)mw[k]->ne2 ||
                !row_bytes(t->type, t->ne[0]) || (t->type != T_Q2_K && t->type != T_Q3_K && t->type != T_Q4_K)) {
                fprintf(stderr, "shadow: %s missing, of another shape or not q2_K / q3_K / q4_K\n", name); exit(1);
            }
            g->sw[il][k] = (W){ t->data, t->type, (int64_t)t->ne[0], (int64_t)t->ne[1], (int64_t)t->ne[2] };
            ts[n++] = t;
        }
    }
    map_tensors(g, &g->shf, ts, n);
    g->shadow = 1;
    size_t bytes = 0; for (int i = 0; i < n; i++) bytes += gguf_tensor_nbytes(ts[i]);
    fprintf(stderr, "shadow experts: %s (%.1f GB)\n", gguf_type_name(ts[0]->type), bytes / 1e9);
}

// next region of n floats in a buffer being laid out (top = floats used so far), 64-float aligned
static uint32_t region(size_t *top, size_t n) {
    uint32_t o = (uint32_t)*top;
    *top += (n + 63) & ~(size_t)63;
    return o;
}

// small f32 weights (norms, conv kernels, dt, A) dequantized into one buffer
static void load_small_weights(gpu *g, metalmoe *m) {
    size_t HD = (size_t)m->n_embd * m->hc, Dk = m->ssm_d_state, C = Dk * m->ssm_n_group * 2 + Dk * m->ssm_dt_rank, top = 0;
    int NL = m->n_layer + m->has_mtp;
    for (int il = 0; il < NL; il++) {
        layer *l = &m->L[il]; soffs *so = &g->so[il];
        so->hc_attn_norm = region(&top, HD); so->hc_ffn_norm = region(&top, HD);
        if (l->recurrent) {
            so->conv = region(&top, m->ssm_conv_k * C); so->dtb = region(&top, m->ssm_dt_rank);
            so->a = region(&top, m->ssm_dt_rank); so->ssm_norm = region(&top, Dk);
        } else { so->qn = region(&top, m->head_dim); so->kn = region(&top, m->head_dim); }
        if (l->compress > 0) { so->iqn = region(&top, m->idx_dim); so->ikn = region(&top, m->idx_dim); }
        if (l->ple) {
            so->ple_wk = region(&top, HD); so->ple_wq = region(&top, HD); so->ple_wc = region(&top, HD);
            so->ple_conv = region(&top, m->ple_conv_k * HD);
        }
        if (m->abl[il]) so->abl = region(&top, (size_t)m->n_embd * m->abl_k);
    }
    g->s_out_norm = region(&top, HD);
    if (m->has_mtp) { g->s_enorm = region(&top, m->n_embd); g->s_hnorm = region(&top, HD); g->s_head_norm = region(&top, HD); }
    g->S = [g->dev newBufferWithLength:top * 4 options:MTLResourceStorageModeShared];
    float *S = g->S.contents;
#define FILL(off, w, n) dequant_row((w).type, (w).d, S + (off), (n))
    for (int il = 0; il < NL; il++) {
        layer *l = &m->L[il]; soffs *so = &g->so[il];
        FILL(so->hc_attn_norm, l->hc_attn_norm, HD); FILL(so->hc_ffn_norm, l->hc_ffn_norm, HD);
        if (l->recurrent) {
            FILL(so->conv, l->conv1d, m->ssm_conv_k * C); FILL(so->dtb, l->dt_bias, m->ssm_dt_rank);
            FILL(so->a, l->ssm_a, m->ssm_dt_rank); FILL(so->ssm_norm, l->ssm_norm, Dk);
        } else { FILL(so->qn, l->q_norm, m->head_dim); FILL(so->kn, l->k_norm, m->head_dim); }
        if (l->compress > 0) { FILL(so->iqn, l->idx_qn, m->idx_dim); FILL(so->ikn, l->idx_kn, m->idx_dim); }
        if (l->ple) {
            FILL(so->ple_wk, l->ple_norm_key, HD); FILL(so->ple_wq, l->ple_norm_query, HD);
            FILL(so->ple_wc, l->ple_norm_conv, HD); FILL(so->ple_conv, l->ple_conv1d, m->ple_conv_k * HD);
        }
        if (m->abl[il]) memcpy(S + so->abl, m->abl[il], (size_t)m->n_embd * m->abl_k * sizeof(float));
    }
    FILL(g->s_out_norm, m->out_hc_norm, HD);
    if (m->has_mtp) { FILL(g->s_enorm, m->mtp_enorm, m->n_embd); FILL(g->s_hnorm, m->mtp_hnorm, HD); FILL(g->s_head_norm, m->mtp_head_norm, HD); }
#undef FILL
}

// per-block scratch: activations, int lists, packed half activations, CPU staging
static void alloc_scratch(gpu *g, metalmoe *m) {
    size_t E = m->n_embd, H = m->hc, HD = E * H, Dk = m->ssm_d_state, HV = m->ssm_dt_rank;
    size_t C = Dk * m->ssm_n_group * 2 + Dk * HV, VD = Dk * HV, QD = (size_t)m->n_head * m->head_dim;
    size_t KD = (size_t)m->n_head_kv * m->head_dim, K = m->n_expert_used, FF = m->n_ff_exp, NPLE = (size_t)m->ple_n_heads * m->ple_head_dim;
    size_t top = 0;
#define TZ(n) region(&top, (size_t)(n) * T_MAX)
    g->res = TZ(HD); g->xn = TZ(HD); g->lo = TZ(m->hc_lr + H); g->inj = TZ(H); g->gate = TZ(HD); g->cur = TZ(E); g->blk = TZ(E);
    g->qkvz = TZ(C + VD); g->ba = TZ(2 * HV); g->conv = TZ(C); g->o = TZ(VD);
    g->gw = TZ(VD); g->gu = TZ(VD); g->gaq = TZ(HV * 64); g->gg = TZ(HV);
    g->qf = TZ(2 * QD); g->kraw = TZ(KD); g->vraw = TZ(KD); g->q = TZ(QD); g->qh = TZ(QD / 2); g->gt = TZ(QD); g->att = TZ(QD);
    g->attp = region(&top, (size_t)MV_MAX_T * m->n_head * ATT_SPLIT_CAP * (m->head_dim + 2));
    g->kri = TZ(m->idx_dim); g->qi = TZ((size_t)m->idx_n_head * m->idx_dim);
    g->lg = TZ(m->n_expert); g->w = TZ(K); g->lg2 = TZ(m->n_expert); g->w2 = TZ(K); g->ea = TZ(K * FF); g->eb = TZ(K * FF); g->eo = TZ(K * E);
    g->sa = TZ(m->n_ff_shexp); g->sb = TZ(m->n_ff_shexp); g->sh = TZ(E); g->sg = TZ(1);
    g->emb = TZ(NPLE); g->pkey = TZ(HD); g->pval = TZ(E); g->pgated = TZ(HD); g->pnrm = TZ(HD);
    g->logits = region(&top, (size_t)MV_MAX_T * m->n_vocab); g->mtp_logits = region(&top, m->n_vocab);
    if (m->has_mtp) g->mres = TZ(HD);
#undef TZ
    g->act = [g->dev newBufferWithLength:top * 4 options:MTLResourceStorageModeShared];

    g->i_ids = 0; g->i_list = T_MAX * K; g->i_cnt = g->i_list + m->n_expert * T_MAX;
    g->i_offs = g->i_cnt + m->n_expert; g->i_prow = g->i_offs + m->n_expert; g->i_tok = g->i_prow + T_MAX * K;
    g->i_tbl = g->i_tok + 2 * T_MAX + 1; g->i_pred = g->i_tbl + m->n_layer * m->n_expert;
    g->I = [g->dev newBufferWithLength:(g->i_pred + (size_t)T_MAX * K) * 4 options:MTLResourceStorageModeShared];
    g->rmg = [g->dev newBufferWithLength:(size_t)m->n_ctx * 8 options:MTLResourceStorageModeShared];
    g->ecnt = [g->dev newBufferWithLength:(size_t)m->n_layer * m->n_expert * 4 options:MTLResourceStorageModeShared];

    size_t xw = K * (E > FF ? E : FF);   // widest packed row set per token: MoE entries, or a dense input
    size_t dense[] = { HD, VD, 2 * QD, QD, C + VD, (size_t)m->n_ff_shexp };
    for (int i = 0; i < 6; i++) if (dense[i] > xw) xw = dense[i];
    g->xh = [g->dev newBufferWithLength:(size_t)T_MAX * xw * 2 options:MTLResourceStorageModePrivate];

    for (int i = 0; i < 2; i++)
        g->stg[i] = [g->dev newBufferWithLength:(size_t)T_MAX * (HD + NPLE) * 4 options:MTLResourceStorageModeShared];
}

// a buffer that grows with n_ctx: fail with its size instead of crashing later on nil
static id<MTLBuffer> ctx_buf(gpu *g, size_t len, const char *what) {
    id<MTLBuffer> b = [g->dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
    if (!b) { fprintf(stderr, "cannot allocate %s (%zu MB): lower n_ctx\n", what, len >> 20); exit(1); }
    return b;
}

// state carried across blocks: recurrent states, K/V and indexer caches, PLE conv history
static void alloc_state(gpu *g, metalmoe *m) {
    size_t Dk = m->ssm_d_state, C = Dk * m->ssm_n_group * 2 + Dk * m->ssm_dt_rank, KD = (size_t)m->n_head_kv * m->head_dim;
    size_t HD = (size_t)m->n_embd * m->hc;
    for (int il = 0; il < m->n_layer + m->has_mtp; il++) {
        layer *l = &m->L[il];
        if (l->recurrent) {
            g->conv_state[il] = [g->dev newBufferWithLength:(m->ssm_conv_k - 1) * C * 4 options:MTLResourceStorageModeShared];
            g->ssm_state[il] = [g->dev newBufferWithLength:m->ssm_dt_rank * Dk * Dk * 4 options:MTLResourceStorageModeShared];
            // verify checkpoints: the state after each of a block's first MV_MAX_T - 1 tokens
            g->ck_conv[il] = m->has_mtp ? [g->dev newBufferWithLength:(MV_MAX_T - 1) * g->conv_state[il].length options:MTLResourceStorageModePrivate] : g->conv_state[il];
            g->ck_ssm[il] = m->has_mtp ? [g->dev newBufferWithLength:(MV_MAX_T - 1) * g->ssm_state[il].length options:MTLResourceStorageModePrivate] : g->ssm_state[il];
            continue;
        }
        g->kv_rb = g->kv_q8 ? KD / 32 * 34 : KD * 2;
        g->kc[il] = ctx_buf(g, (size_t)m->n_ctx * g->kv_rb, "K cache");
        g->vc[il] = ctx_buf(g, (size_t)m->n_ctx * g->kv_rb, "V cache");
        if (l->compress > 0) {
            int kp = l->compress;
            g->ikr[il] = ctx_buf(g, (size_t)m->n_ctx * m->idx_dim * 4, "indexer keys");
            g->ikp[il] = ctx_buf(g, (size_t)(m->n_ctx / kp + 1) * m->idx_dim * 4, "indexer pooled keys");
            uint32_t nw = (uint32_t)((m->n_ctx / kp + 31) / 32);
            if (nw > g->nw) g->nw = nw;
        }
    }
    if (g->nw) {
        g->sel = ctx_buf(g, (size_t)T_MAX * g->nw * 4, "pool selection");
        g->sc = ctx_buf(g, (size_t)T_MAX * g->nw * 32 * 4, "pool scores");
    } else g->sel = g->sc = [g->dev newBufferWithLength:4 options:MTLResourceStorageModePrivate];
    g->mpos = [g->dev newBufferWithLength:(size_t)m->n_ctx * 16 options:MTLResourceStorageModeShared];
    g->hist = [g->dev newBufferWithLength:(size_t)(m->ple_conv_k - 1) * m->ple_ngram * HD * 4 options:MTLResourceStorageModeShared];
    g->ck_hist = m->has_mtp ? [g->dev newBufferWithLength:(MV_MAX_T - 1) * g->hist.length options:MTLResourceStorageModePrivate] : g->hist;
}

int metalmoe_gpu_init(metalmoe *m) {
    gpu *g = calloc(1, sizeof *g);
    g->dev = MTLCreateSystemDefaultDevice();
    if (!g->dev) return -1;
    g->cq = [g->dev newCommandQueue];
    if (load_pipelines(g)) return -1;
    map_weights(g, m);
    map_shadow(g, m);
    load_small_weights(g, m);
    alloc_scratch(g, m);
    alloc_state(g, m);
    ecache_init(g, m);
    m->gpu = g;
    metalmoe_gpu_reset(m);
    return 0;
}

struct vit *metalmoe_vit(metalmoe *m, const char *mmproj) { return vit_load(m->gpu, mmproj, VIT_QWEN4, m->tok, m->n_embd); }

void metalmoe_gpu_reset(metalmoe *m) {
    gpu *g = m->gpu;
    for (int il = 0; il < m->n_layer; il++) if (m->L[il].recurrent) {
        memset(g->conv_state[il].contents, 0, g->conv_state[il].length);
        memset(g->ssm_state[il].contents, 0, g->ssm_state[il].length);
    }
    memset(g->hist.contents, 0, g->hist.length);
    m->n_past = 0; g->mtp_pending = 0;
}

struct metalmoe_snap { id<MTLBuffer> buf; int32_t *tokens; int n, kv; };
#define SNAP_REGIONS (4 * MAX_LAYERS + 8)

// The buffers a snapshot of n positions copies, in order, and the bytes of each: recurrent states and PLE history
// whole, the M-RoPE positions before n; with kv the K/V and raw indexer rows before n and the pools they complete.
static int snap_regions(metalmoe *m, int n, int kv, id<MTLBuffer> *b, size_t *len) {
    gpu *g = m->gpu; int r = 0;
    size_t ID = (size_t)m->idx_dim * 4;
    for (int il = 0; il < m->n_layer + m->has_mtp; il++) {
        layer *l = &m->L[il];
        if (l->recurrent) {
            b[r] = g->conv_state[il]; len[r++] = g->conv_state[il].length;
            b[r] = g->ssm_state[il]; len[r++] = g->ssm_state[il].length;
        } else if (kv) {
            b[r] = g->kc[il]; len[r++] = n * g->kv_rb;
            b[r] = g->vc[il]; len[r++] = n * g->kv_rb;
            if (l->compress > 0) { b[r] = g->ikr[il]; len[r++] = n * ID; b[r] = g->ikp[il]; len[r++] = n / l->compress * ID; }
        }
    }
    b[r] = g->hist; len[r++] = g->hist.length;
    b[r] = g->mpos; len[r++] = (size_t)n * 16;
    return r;
}

static int snap_copy(metalmoe *m, const metalmoe_snap *s, int save) {
    gpu *g = m->gpu;
    id<MTLBuffer> b[SNAP_REGIONS]; size_t len[SNAP_REGIONS], off = 0;
    int r = snap_regions(m, s->n, s->kv, b, len);
    id<MTLCommandBuffer> cb = [g->cq commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    for (int i = 0; i < r; off += len[i++]) if (len[i]) {
        if (save) [bl copyFromBuffer:b[i] sourceOffset:0 toBuffer:s->buf destinationOffset:off size:len[i]];
        else [bl copyFromBuffer:s->buf sourceOffset:off toBuffer:b[i] destinationOffset:0 size:len[i]];
    }
    [bl endEncoding]; [cb commit]; [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted ? 0 : -1;
}

metalmoe_snap *metalmoe_gpu_snap(metalmoe *m, int kv) {
    id<MTLBuffer> b[SNAP_REGIONS]; size_t len[SNAP_REGIONS], total = 0;
    int r = snap_regions(m, m->n_past, kv, b, len);
    for (int i = 0; i < r; i++) total += len[i];
    metalmoe_snap *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->n = m->n_past; s->kv = kv;
    s->buf = [((gpu *)m->gpu)->dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    s->tokens = malloc((s->n + 1) * sizeof *s->tokens);
    if (!s->buf || !s->tokens || snap_copy(m, s, 1)) { metalmoe_snap_free(s); return NULL; }
    memcpy(s->tokens, m->tokens, s->n * sizeof *s->tokens);
    return s;
}

// The MTP entry of the snapshot's last position waits for a token that is not known: it stays unwritten, which can
// only lower the acceptance of drafts there (the target checks every draft).
int metalmoe_gpu_restore(metalmoe *m, const metalmoe_snap *s) {
    if (snap_copy(m, s, 0)) { metalmoe_gpu_reset(m); return -1; }
    memcpy(m->tokens, s->tokens, s->n * sizeof *s->tokens);
    m->n_past = s->n; ((gpu *)m->gpu)->mtp_pending = 0;
    return 0;
}

void metalmoe_snap_free(metalmoe_snap *s) {
    if (!s) return;
    [s->buf release]; free(s->tokens); free(s);
}

int metalmoe_snap_n(const metalmoe_snap *s, const int32_t **tokens) { if (tokens) *tokens = s->tokens; return s->n; }

// file: magic, version, n, kv, bytes, the n tokens, the state bytes
#define SNAP_MAGIC 0x50534e51u   // "QNSP"
int metalmoe_snap_write(const metalmoe_snap *s, FILE *f) {
    uint32_t h[4] = { SNAP_MAGIC, 2, (uint32_t)s->n, (uint32_t)s->kv };
    uint64_t len = s->buf.length;
    return fwrite(h, sizeof h, 1, f) == 1 && fwrite(&len, sizeof len, 1, f) == 1 &&
           fwrite(s->tokens, sizeof *s->tokens, s->n, f) == (size_t)s->n && fwrite(s->buf.contents, 1, len, f) == len ? 0 : -1;
}

// Only a snapshot of this model's layout: its size must be what metalmoe_gpu_snap would make here for n and kv.
metalmoe_snap *metalmoe_snap_read(metalmoe *m, FILE *f) {
    uint32_t h[4]; uint64_t len;
    if (fread(h, sizeof h, 1, f) != 1 || fread(&len, sizeof len, 1, f) != 1 || h[0] != SNAP_MAGIC || h[1] != 2 ||
        h[2] > (uint32_t)m->n_ctx || h[3] > 1) return NULL;
    id<MTLBuffer> b[SNAP_REGIONS]; size_t sz[SNAP_REGIONS], total = 0;
    int r = snap_regions(m, (int)h[2], (int)h[3], b, sz);
    for (int i = 0; i < r; i++) total += sz[i];
    if (len != total) return NULL;
    metalmoe_snap *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->n = (int)h[2]; s->kv = (int)h[3];
    s->tokens = malloc((s->n + 1) * sizeof *s->tokens);
    s->buf = [((gpu *)m->gpu)->dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    int ok = s->tokens && s->buf && fread(s->tokens, sizeof *s->tokens, s->n, f) == (size_t)s->n &&
             fread(s->buf.contents, 1, total, f) == total;
    for (int i = 0; ok && i < s->n; i++) ok = s->tokens[i] >= 0 && s->tokens[i] < m->n_vocab;
    if (!ok) { metalmoe_snap_free(s); return NULL; }
    return s;
}
