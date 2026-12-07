// Attention kernels vs a CPU reference on synthetic data: fa (masked dense walk), fa_sparse (gathers only the
// QSA-selected pools) and attn (decode path, split-K), all fed the same K/V cache, queries and pool selection.
// The reference applies the QSA mask in double precision. K/V hold q8_0-representable values, so the q8_0 cache
// variants (METALMOE_KV=q8: attn_q8, fa_q8, fa_sparse_q8) run on the same values against the same reference. No model needed.
// usage: attn_kernel_test
#import <Metal/Metal.h>
#include "gpu_params.h"
#include "kernels_src.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { D = 256, NH = 16, NKV = 2, G = NH / NKV, KP = 4, TOP = 512, SPLIT_MAX = 64 };
#define TOL 5e-3   // half K/V/P: expected max error ~1e-3 on outputs of magnitude ~0.5

static id<MTLDevice> dev;
static id<MTLCommandQueue> cq;
static id<MTLComputePipelineState> p_fa, p_fa_sparse, p_attn, p_merge, p_fa_q8, p_fa_sparse_q8, p_attn_q8;

static uint32_t rng = 12345;
static float frand(void) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) / 16777216.0f * 2 - 1; }
static uint32_t irand(uint32_t n) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) % n; }
static double sigm(double x) { return 1 / (1 + exp(-x)); }

static id<MTLComputePipelineState> mkpipe(id<MTLLibrary> lib, const char *name) {
    NSError *err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
    if (!p) { fprintf(stderr, "pipeline %s missing\n", name); exit(1); }
    return p;
}

// same rule as qsa_keep in attention.metal
static int keep(const uint32_t *srow, int pos, int k, int use_sel) {
    int nv = (pos + 1) / KP, j = k / KP;
    return !use_sel || nv <= TOP || j >= nv || ((srow[j >> 5] >> (j & 31)) & 1);
}

typedef struct {
    int pos0, T, use_sel, n, nw;
    id<MTLBuffer> A, kc, vc, qh, sel, kq, vq;   // kq, vq: the same K/V as q8_0 rows
    ATT p;
    double *ref, *ref_nomask;   // [T][NH][D]
} tcase;

static void setup(tcase *c, int pos0, int T, int use_sel) {
    memset(c, 0, sizeof *c);
    c->pos0 = pos0; c->T = T; c->use_sel = use_sel; c->n = pos0 + T; c->nw = (c->n / KP + 31) / 32 + 1;
    size_t QD = NH * D, KD = NKV * D;
    c->kc = [dev newBufferWithLength:(size_t)c->n * KD * 2 options:MTLResourceStorageModeShared];
    c->vc = [dev newBufferWithLength:(size_t)c->n * KD * 2 options:MTLResourceStorageModeShared];
    c->qh = [dev newBufferWithLength:(size_t)T * QD * 2 options:MTLResourceStorageModeShared];
    c->sel = [dev newBufferWithLength:(size_t)T * c->nw * 4 options:MTLResourceStorageModeShared];
    size_t part = (size_t)T * NH * SPLIT_MAX * (D + 2);
    c->A = [dev newBufferWithLength:(3 * T * QD + part) * 4 options:MTLResourceStorageModeShared];
    __fp16 *kc = c->kc.contents, *vc = c->vc.contents, *qh = c->qh.contents;
    float *A = c->A.contents;
    uint32_t *sel = c->sel.contents;
    c->kq = [dev newBufferWithLength:(size_t)c->n * KD / 32 * 34 options:MTLResourceStorageModeShared];
    c->vq = [dev newBufferWithLength:(size_t)c->n * KD / 32 * 34 options:MTLResourceStorageModeShared];
    for (int kv = 0; kv < 2; kv++) {   // blocks of 32: q8_0 as attn_prep_q8 writes it, the half cache gets the same values
        __fp16 *h = kv ? vc : kc; uint8_t *q = (kv ? c->vq : c->kq).contents;
        for (size_t b = 0; b < (size_t)c->n * KD / 32; b++) {
            float x[32], amax = 0;
            for (int i = 0; i < 32; i++) { x[i] = frand(); amax = fmaxf(amax, fabsf(x[i])); }
            float d = amax / 127; __fp16 dh = d;
            memcpy(q + b * 34, &dh, 2);
            for (int i = 0; i < 32; i++) {
                int8_t v = (int8_t)rintf(x[i] / d);
                q[b * 34 + 2 + i] = (uint8_t)v;
                h[b * 32 + i] = (__fp16)((float)dh * v);
            }
        }
    }
    // queries scaled up so the softmax is peaked and the mask matters; f32 copy holds the same half values
    for (int t = 0; t < T; t++) for (int h = 0; h < NH; h++) for (int d = 0; d < D; d++) {
        __fp16 v = 8 * frand();
        A[(size_t)t * QD + h * D + d] = v;
        qh[(((size_t)(h / G) * T + t) * G + h % G) * D + d] = v;
        A[T * QD + (size_t)t * QD + h * D + d] = 2 * frand();   // gate
    }
    // selection like idx_select: exactly TOP of the token's nv complete pools, when it sees more than TOP
    memset(sel, 0, (size_t)T * c->nw * 4);
    int *perm = malloc((c->n / KP + 1) * sizeof *perm);
    for (int t = 0; t < T; t++) {
        int nv = (pos0 + t + 1) / KP;
        if (nv <= TOP) continue;
        for (int j = 0; j < nv; j++) perm[j] = j;
        for (int i = 0; i < TOP; i++) {
            int r = i + irand(nv - i), x = perm[i]; perm[i] = perm[r]; perm[r] = x;
            sel[(size_t)t * c->nw + (perm[i] >> 5)] |= 1u << (perm[i] & 31);
        }
    }
    free(perm);
    c->p = (ATT){ .D = D, .NH = NH, .NKV = NKV, .pos0 = pos0, .T = T, .q_off = 0, .gate_off = T * QD, .att_off = 2 * T * QD,
                  .use_sel = use_sel, .kpool = KP, .top_pools = TOP, .nw = c->nw, .n_split = 1, .part_off = 3 * T * QD };

    // reference: masked and unmasked softmax attention, gated
    c->ref = malloc((size_t)T * QD * sizeof(double)); c->ref_nomask = malloc((size_t)T * QD * sizeof(double));
    double *s = malloc(c->n * sizeof(double)), *o = malloc(D * sizeof(double)), *o2 = malloc(D * sizeof(double));
    for (int t = 0; t < T; t++) for (int h = 0; h < NH; h++) {
        int pos = pos0 + t, kh = h / G;
        const float *q = A + (size_t)t * QD + h * D;
        const uint32_t *srow = sel + (size_t)t * c->nw;
        double mx = -INFINITY, mx2 = -INFINITY;
        for (int k = 0; k <= pos; k++) {
            const __fp16 *kk = kc + (size_t)k * KD + kh * D;
            double a = 0; for (int d = 0; d < D; d++) a += q[d] * (double)kk[d];
            s[k] = a / sqrt(D);
            mx2 = fmax(mx2, s[k]);
            if (keep(srow, pos, k, use_sel)) mx = fmax(mx, s[k]);
        }
        double l = 0, l2 = 0;
        memset(o, 0, D * sizeof(double)); memset(o2, 0, D * sizeof(double));
        for (int k = 0; k <= pos; k++) {
            const __fp16 *vv = vc + (size_t)k * KD + kh * D;
            double w2 = exp(s[k] - mx2), w = keep(srow, pos, k, use_sel) ? exp(s[k] - mx) : 0;
            l += w; l2 += w2;
            for (int d = 0; d < D; d++) { o[d] += w * vv[d]; o2[d] += w2 * vv[d]; }
        }
        for (int d = 0; d < D; d++) {
            size_t i = (size_t)t * QD + h * D + d;
            double gt = sigm(A[T * QD + i]);
            c->ref[i] = o[d] / l * gt; c->ref_nomask[i] = o2[d] / l2 * gt;
        }
    }
    free(s); free(o); free(o2);
}

// run one kernel on the case; returns max |out - ref| (and vs the unmasked reference in *err_nomask)
static double run(tcase *c, id<MTLComputePipelineState> ps, int n_split, double *err_nomask) {
    size_t QD = NH * D;
    float *A = c->A.contents;
    memset(A + 2 * c->T * QD, 0, (size_t)c->T * QD * 4);
    c->p.n_split = n_split; c->p.split_keys = 8; c->p.split_max = n_split;   // splits of ceil(n / n_split) keys
    id<MTLCommandBuffer> cb = [cq commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    int q8 = ps == p_attn_q8 || ps == p_fa_q8 || ps == p_fa_sparse_q8;
    [e setBuffer:c->A offset:0 atIndex:0]; [e setBuffer:q8 ? c->kq : c->kc offset:0 atIndex:1]; [e setBuffer:q8 ? c->vq : c->vc offset:0 atIndex:2];
    [e setBytes:&c->p length:sizeof c->p atIndex:3]; [e setBuffer:c->qh offset:0 atIndex:4]; [e setBuffer:c->sel offset:0 atIndex:5];
    [e setComputePipelineState:ps];
    if (ps == p_attn || ps == p_attn_q8) {   // same grid as encode_attention
        int QT = c->T >= 4 && 32 * G * 4 <= 1024 ? 4 : 1;
        [e dispatchThreadgroups:MTLSizeMake((c->T + QT - 1) / QT * NKV * n_split, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * G * QT, 1, 1)];
        if (n_split > 1) {
            [e setComputePipelineState:p_merge];
            [e dispatchThreadgroups:MTLSizeMake(c->T * NH, 1, 1) threadsPerThreadgroup:MTLSizeMake(D, 1, 1)];
        }
    } else {
        int QT = 32 / G;
        [e dispatchThreadgroups:MTLSizeMake((c->T + QT - 1) / QT * NKV, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) { fprintf(stderr, "GPU error\n"); exit(1); }
    double err = 0, err2 = 0;
    for (size_t i = 0; i < (size_t)c->T * QD; i++) {
        double y = A[2 * c->T * QD + i];
        if (!isfinite(y)) return INFINITY;
        err = fmax(err, fabs(y - c->ref[i])); err2 = fmax(err2, fabs(y - c->ref_nomask[i]));
    }
    *err_nomask = err2;
    return err;
}

static int fails = 0;
static void check(tcase *c, const char *name, id<MTLComputePipelineState> ps, int n_split) {
    double e2, e = run(c, ps, n_split, &e2);
    int ok = e < TOL;
    fails += !ok;
    printf("  %-12s split %-2d  max err %.2e  (vs unmasked %.2e)  %s\n", name, n_split, e, e2, ok ? "OK" : "FAIL");
}

int main(void) {
    dev = MTLCreateSystemDefaultDevice(); cq = [dev newCommandQueue];
    NSString *src = [[NSString alloc] initWithBytes:kernels_metal length:kernels_metal_len encoding:NSUTF8StringEncoding];
    MTLCompileOptions *opt = [MTLCompileOptions new]; opt.languageVersion = MTLLanguageVersion4_0;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) { fprintf(stderr, "metal compile: %s\n", err.localizedDescription.UTF8String); return 1; }
    p_fa = mkpipe(lib, "fa"); p_fa_sparse = mkpipe(lib, "fa_sparse"); p_attn = mkpipe(lib, "attn"); p_merge = mkpipe(lib, "attn_merge");
    p_fa_q8 = mkpipe(lib, "fa_q8"); p_fa_sparse_q8 = mkpipe(lib, "fa_sparse_q8"); p_attn_q8 = mkpipe(lib, "attn_q8");

    // pos0, T, use_sel: dense; selection with nv crossing TOP inside the block; long context, partial groups, decode
    // { 102, 2, 0 }: a short decode block (MTP verify) split 3 and 6 ways
    int cases[][3] = { { 100, 64, 0 }, { 2030, 64, 1 }, { 3001, 64, 1 }, { 12345, 37, 1 }, { 12345, 3, 1 }, { 20001, 1, 1 },
                       { 102, 2, 0 }, { 100, 2, 0 } };
    for (int i = 0; i < (int)(sizeof cases / sizeof *cases); i++) {
        tcase c; setup(&c, cases[i][0], cases[i][1], cases[i][2]);
        printf("pos0 %d T %d use_sel %d\n", c.pos0, c.T, c.use_sel);
        check(&c, "fa", p_fa, 1);
        if (c.use_sel) check(&c, "fa_sparse", p_fa_sparse, 1);
        int ns = c.n / 64 < 1 ? 1 : c.n / 64 > SPLIT_MAX ? SPLIT_MAX : c.n / 64;
        check(&c, "attn", p_attn, 1);
        if (ns > 1) check(&c, "attn", p_attn, ns);
        if (c.n > 7 * 64) check(&c, "attn", p_attn, 7);   // uneven split lengths
        if (c.T <= 4 && c.n < 7 * 64) { check(&c, "attn", p_attn, 3); check(&c, "attn", p_attn, 6); }
        check(&c, "fa_q8", p_fa_q8, 1);
        if (c.use_sel) check(&c, "fa_sparse_q8", p_fa_sparse_q8, 1);
        check(&c, "attn_q8", p_attn_q8, ns);
        free(c.ref); free(c.ref_nomask);
    }
    printf("%s\n", fails ? "FAILED" : "all passed");
    return fails != 0;
}
