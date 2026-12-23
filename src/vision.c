// Image encoder of Qwen4 (mmproj GGUF, projector qwen3vl_merger), CPU + Accelerate.
// Reference: llama.cpp tools/mtmd: models/qwen3vl.cpp (graph), mtmd-image.cpp (smart_resize, Pillow bicubic),
// ggml rope_multi in VISION mode and bilinear align-corners interpolation (ggml-cpu ops.cpp).
//
// Pixels: resized to multiples of 32, scaled to [-1, 1]. 16x16 patches, ordered by 2x2 merge window (ty, tx, dy, dx).
// Patch conv (the two temporal kernels summed: a still image is both frames) + bias + learned position embedding
// (48x48, bilinear to the patch grid). 27 pre-norm blocks: LayerNorm, qkv (bias), 2D rope (pairs 0-17 by the patch
// row, 18-35 by the column, dims i and i + 36), full attention, out proj, LayerNorm, up + gelu + down. Post LayerNorm,
// each window's 4 patches concatenated (4608), mm.0 + gelu, mm.2 -> the language model's embedding (2048).
#include "vision.h"
#include "gguf.h"
#include "quant.h"
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <ImageIO/ImageIO.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define VMAX_LAYERS 64
typedef struct { const gtensor *w, *b; } lin;
typedef struct { lin ln1, qkv, out, ln2, up, down; } vblock;
struct vision {
    gguf g;
    int E, FF, NL, NH, P, n_out;   // hidden, ffn, layers, heads, patch side, LM embedding
    float eps;
    const gtensor *pe0, *pe1, *pb, *pos;
    vblock L[VMAX_LAYERS];
    lin post, mm0, mm2;
};

static const gtensor *tensor(vision *v, const char *name, int n0, int n1) {
    const gtensor *t = gguf_tensor(&v->g, name);
    if (!t || (int)t->ne[0] != n0 || (int)t->ne[1] != n1 || (t->type != T_F32 && t->type != T_BF16)) {
        fprintf(stderr, "mmproj: %s missing or not [%d,%d] f32/bf16\n", name, n0, n1);
        return NULL;
    }
    return t;
}
// weight [in, out] (f32 or bf16) and f32 bias [nb]; a LayerNorm: f32 weight [E, 1] and bias [E]. blk < 0: name is whole
static int get_lin(vision *v, lin *l, int blk, const char *name, int in, int out, int nb) {
    char n[96];
    if (blk >= 0) snprintf(n, sizeof n, "v.blk.%d.%s.weight", blk, name); else snprintf(n, sizeof n, "%s.weight", name);
    l->w = tensor(v, n, in, out);
    if (blk >= 0) snprintf(n, sizeof n, "v.blk.%d.%s.bias", blk, name); else snprintf(n, sizeof n, "%s.bias", name);
    l->b = tensor(v, n, nb, 1);
    return l->w && l->b && l->b->type == T_F32 && (out > 1 || l->w->type == T_F32);
}
static long kv_int(const gguf *g, const char *k) { const gkv *v = gguf_find(g, k); return v ? (long)v->v.u : -1; }

vision *vision_load(const char *path) {
    vision *v = calloc(1, sizeof *v);
    if (!v || gguf_open(&v->g, path)) { fprintf(stderr, "cannot open %s\n", path); free(v); return NULL; }
    const gkv *pt = gguf_find(&v->g, "clip.projector_type");
    if (!pt || pt->type != GT_STR || pt->v.s.n != 14 || memcmp(pt->v.s.s, "qwen3vl_merger", 14)) {
        fprintf(stderr, "mmproj: projector must be qwen3vl_merger\n"); return NULL;
    }
    v->E = (int)kv_int(&v->g, "clip.vision.embedding_length"); v->FF = (int)kv_int(&v->g, "clip.vision.feed_forward_length");
    v->NL = (int)kv_int(&v->g, "clip.vision.block_count"); v->NH = (int)kv_int(&v->g, "clip.vision.attention.head_count");
    v->P = (int)kv_int(&v->g, "clip.vision.patch_size"); v->n_out = (int)kv_int(&v->g, "clip.vision.projection_dim");
    const gkv *e = gguf_find(&v->g, "clip.vision.attention.layer_norm_epsilon");
    v->eps = e ? (float)e->v.f : 1e-6f;
    // the 2D rope and the 2x2 merge are fixed: head size 72 (36 pairs, 18 per axis), patch 16
    if (v->E <= 0 || v->NH <= 0 || v->E / v->NH != 72 || v->E % v->NH || v->P != 16 || v->NL <= 0 || v->NL > VMAX_LAYERS ||
        v->FF <= 0 || v->n_out <= 0) { fprintf(stderr, "mmproj: unsupported hyperparameters\n"); return NULL; }
    int E = v->E, ok = 1;
#define T(dst, name, a, b) ok &= (dst = tensor(v, name, a, b)) != NULL
    T(v->pe0, "v.patch_embd.weight", 16, 16); T(v->pe1, "v.patch_embd.weight.1", 16, 16);
    T(v->pb, "v.patch_embd.bias", E, 1); T(v->pos, "v.position_embd.weight", E, 2304);
    ok &= v->pe0 && v->pe0->ne[2] == 3 && v->pe0->ne[3] == (uint64_t)E && v->pe0->type == T_F32 && v->pe1 && v->pe1->type == T_F32 &&
          v->pos && v->pos->type == T_F32 && v->pb && v->pb->type == T_F32;
    for (int i = 0; i < v->NL; i++) {
        vblock *l = &v->L[i];
        ok &= get_lin(v, &l->ln1, i, "ln1", E, 1, E) & get_lin(v, &l->ln2, i, "ln2", E, 1, E) &
              get_lin(v, &l->qkv, i, "attn_qkv", E, 3 * E, 3 * E) & get_lin(v, &l->out, i, "attn_out", E, E, E) &
              get_lin(v, &l->up, i, "ffn_up", E, v->FF, v->FF) & get_lin(v, &l->down, i, "ffn_down", v->FF, E, E);
    }
    ok &= get_lin(v, &v->post, -1, "v.post_ln", E, 1, E) & get_lin(v, &v->mm0, -1, "mm.0", 4 * E, 4 * E, 4 * E) &
          get_lin(v, &v->mm2, -1, "mm.2", 4 * E, v->n_out, v->n_out);
#undef T
    if (!ok) return NULL;
    return v;
}


// ---------------------------------------------------------------- image in
uint8_t *vision_decode(const void *data, size_t len, int *w, int *h) {
    CFDataRef d = CFDataCreate(NULL, data, (CFIndex)len);
    CGImageSourceRef src = d ? CGImageSourceCreateWithData(d, NULL) : NULL;
    // a "thumbnail" of the full size: the picture with its EXIF orientation applied, as a viewer shows a photo
    const void *k[] = { kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform };
    const void *yes[] = { kCFBooleanTrue, kCFBooleanTrue };
    CFDictionaryRef opt = CFDictionaryCreate(NULL, k, yes, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CGImageRef img = src ? CGImageSourceCreateThumbnailAtIndex(src, 0, opt) : NULL;
    uint8_t *rgb = NULL;
    if (img) {
        size_t W = CGImageGetWidth(img), H = CGImageGetHeight(img);
        uint8_t *rgba = W && H && W <= 16384 && H <= 16384 ? malloc(W * H * 4) : NULL;
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        // no alpha in the encoder: draw over opaque white, as a viewer shows a transparent image
        CGContextRef c = rgba ? CGBitmapContextCreate(rgba, W, H, 8, W * 4, cs, kCGImageAlphaNoneSkipLast) : NULL;
        if (c) {
            CGContextSetRGBFillColor(c, 1, 1, 1, 1);
            CGContextFillRect(c, CGRectMake(0, 0, W, H));
            CGContextDrawImage(c, CGRectMake(0, 0, W, H), img);
            rgb = malloc(W * H * 3);
            if (rgb) for (size_t i = 0; i < W * H; i++) memcpy(rgb + 3 * i, rgba + 4 * i, 3);
            *w = (int)W; *h = (int)H;
            CGContextRelease(c);
        }
        CGColorSpaceRelease(cs); free(rgba); CGImageRelease(img);
    }
    CFRelease(opt);
    if (src) CFRelease(src);
    if (d) CFRelease(d);
    return rgb;
}

static int env_int(const char *k, int def) { const char *s = getenv(k); return s && atoi(s) > 0 ? atoi(s) : def; }

// mtmd calc_size_preserved_ratio with qwen3vl's options: round half to even, then fit the pixel bounds (float math)
void vision_size(int w, int h, int *rw, int *rh) {
    const int f = 32;
    int mn = env_int("METALMOE_IMG_MIN_TOKENS", 8) * f * f, mx = env_int("METALMOE_IMG_MAX_TOKENS", 1024) * f * f;
    int wb = (int)nearbyintf((float)w / f) * f, hb = (int)nearbyintf((float)h / f) * f;
    if (wb < f) wb = f;
    if (hb < f) hb = f;
    if ((long)hb * wb > mx) {
        float beta = sqrtf((float)h * w / mx);
        hb = (int)floorf(h / beta / f) * f; wb = (int)floorf(w / beta / f) * f;
        if (hb < f) hb = f;
        if (wb < f) wb = f;
    } else if ((long)hb * wb < mn) {
        float beta = sqrtf((float)mn / ((float)h * w));
        hb = (int)ceilf(h * beta / f) * f; wb = (int)ceilf(w * beta / f) * f;
    }
    *rw = wb; *rh = hb;
}

// Pillow's bicubic (a = -0.5) or Lanczos resampling with 22-bit fixed-point weights, horizontal then vertical (mtmd resize_pillow)
enum { PREC = 22 };
static double sinc(double x) { return x == 0 ? 1 : sin(M_PI * x) / (M_PI * x); }
static double lanczos3(double x) { return -3 <= x && x < 3 ? sinc(x) * sinc(x / 3) : 0; }
static double cubic(double x) {
    const double a = -0.5;
    if (x < 0) x = -x;
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
    return 0;
}
static int weights(int in, int out, int lanczos, int **bounds, int32_t **kk) {
    double scale = (double)in / out, fs = scale < 1 ? 1 : scale, support = (lanczos ? 3 : 2) * fs;
    int ks = (int)ceil(support) * 2 + 1;
    *bounds = malloc(out * 2 * sizeof(int)); *kk = calloc((size_t)out * ks, sizeof(int32_t));
    double *pw = malloc(ks * sizeof(double));
    for (int xx = 0; xx < out; xx++) {
        double c = (xx + 0.5) * scale, ww = 0;
        int xmin = (int)(c - support + 0.5), xmax = (int)(c + support + 0.5);
        if (xmin < 0) xmin = 0;
        if (xmax > in) xmax = in;
        xmax -= xmin;
        for (int x = 0; x < xmax; x++) ww += pw[x] = (lanczos ? lanczos3 : cubic)((x + xmin - c + 0.5) / fs);
        for (int x = 0; x < xmax; x++) {
            double q = ww != 0 ? pw[x] / ww : pw[x];
            (*kk)[(size_t)xx * ks + x] = (int32_t)(q * (1 << PREC) + (q < 0 ? -0.5 : 0.5));
        }
        (*bounds)[2 * xx] = xmin; (*bounds)[2 * xx + 1] = xmax;
    }
    free(pw);
    return ks;
}
static uint8_t clip8(int v) { return v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v; }
uint8_t *vision_resample(const uint8_t *src, int W, int H, int ow, int oh, int lanczos) {
    uint8_t *cur = (uint8_t *)src, *tmp = NULL;
    if (ow != W) {
        int *b; int32_t *k; int ks = weights(W, ow, lanczos, &b, &k);
        tmp = malloc((size_t)ow * H * 3);
        for (int y = 0; y < H; y++) for (int xx = 0; xx < ow; xx++) for (int c = 0; c < 3; c++) {
            int32_t s = 1 << (PREC - 1);
            for (int x = 0; x < b[2 * xx + 1]; x++) s += cur[((size_t)y * W + b[2 * xx] + x) * 3 + c] * k[(size_t)xx * ks + x];
            tmp[((size_t)y * ow + xx) * 3 + c] = clip8(s >> PREC);
        }
        free(b); free(k); cur = tmp; W = ow;
    }
    uint8_t *out = malloc((size_t)W * oh * 3);
    if (oh != H) {
        int *b; int32_t *k; int ks = weights(H, oh, lanczos, &b, &k);
        for (int yy = 0; yy < oh; yy++) for (int i = 0; i < W * 3; i++) {
            int32_t s = 1 << (PREC - 1);
            for (int y = 0; y < b[2 * yy + 1]; y++) s += cur[(size_t)(b[2 * yy] + y) * W * 3 + i] * k[(size_t)yy * ks + y];
            out[(size_t)yy * W * 3 + i] = clip8(s >> PREC);
        }
        free(b); free(k);
    } else memcpy(out, cur, (size_t)W * oh * 3);
    free(tmp);
    return out;
}

// ---------------------------------------------------------------- math
static float *f32_of(const gtensor *t) {   // a weight as f32 rows (bf16 converted, f32 copied)
    int64_t n0 = t->ne[0], n1 = t->ne[1] * t->ne[2] * t->ne[3];
    size_t rb = row_bytes(t->type, n0);
    float *o = malloc((size_t)n0 * n1 * sizeof *o);
    dispatch_apply((size_t)n1, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
        dequant_row(t->type, t->data + r * rb, o + r * n0, n0);
    });
    // read once per picture: its file pages may go first, before the memory of the other apps goes to swap
    uintptr_t a = (uintptr_t)t->data & ~(uintptr_t)16383;
    madvise((void *)a, (uintptr_t)t->data + rb * n1 - a, MADV_DONTNEED);
    return o;
}
// y[N][out] = x[N][in] W^T + b
static void linear(const lin *l, const float *x, float *y, int N) {
    int in = (int)l->w->ne[0], out = (int)l->w->ne[1];
    float *w = f32_of(l->w);
    const float *b = (const float *)l->b->data;
    for (int i = 0; i < N; i++) memcpy(y + (size_t)i * out, b, out * sizeof *b);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, out, in, 1, x, in, w, in, 1, y, out);
    free(w);
}
static void layernorm(const lin *l, const float *x, float *y, int N, int E, float eps) {
    const float *w = (const float *)l->w->data, *b = (const float *)l->b->data;
    dispatch_apply((size_t)N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const float *r = x + i * E; float *o = y + i * E;
        double m = 0, v = 0;
        for (int e = 0; e < E; e++) m += r[e];
        m /= E;
        for (int e = 0; e < E; e++) v += (r[e] - m) * (r[e] - m);
        float s = 1 / sqrtf((float)(v / E) + eps);
        for (int e = 0; e < E; e++) o[e] = (float)(r[e] - m) * s * w[e] + b[e];
    });
}
static void gelu(float *x, size_t n) {   // tanh form, as ggml_gelu
    dispatch_apply((n + 65535) / 65536, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        for (size_t i = c * 65536; i < n && i < c * 65536 + 65536; i++) {
            float v = x[i];
            x[i] = 0.5f * v * (1 + tanhf(0.7978845608f * v * (1 + 0.044715f * v * v)));
        }
    });
}

// ---------------------------------------------------------------- forward
float *vision_encode(vision *v, const uint8_t *rgb, int w, int h, int *nxo, int *nyo) {
    int W, H;
    vision_size(w, h, &W, &H);
    uint8_t *img = vision_resample(rgb, w, h, W, H, 0);
    int E = v->E, NH = v->NH, D = E / NH, PX = W / 16, PY = H / 16, N = PX * PY, MX = PX / 2, MY = PY / 2;
    float *x = malloc((size_t)N * E * 4), *t = malloc((size_t)N * E * 4), *qkv = malloc((size_t)N * 3 * E * 4);
    float *ff = malloc((size_t)N * v->FF * 4), *S = malloc((size_t)N * N * 4);
    int *py = malloc(N * sizeof(int)), *px = malloc(N * sizeof(int));
    if (!img || !x || !t || !qkv || !ff || !S || !py || !px) { free(img); free(x); free(t); free(qkv); free(ff); free(S); free(py); free(px); return NULL; }
    // patch i in merge-window order and its pixels as conv input (channel, row, column), scaled to [-1, 1]
    float *pin = ff;   // N x 768 fits in N x FF
    for (int i = 0; i < N; i++) {
        int win = i / 4, sub = i % 4;
        py[i] = win / MX * 2 + sub / 2; px[i] = win % MX * 2 + sub % 2;
        for (int c = 0; c < 3; c++) for (int ky = 0; ky < 16; ky++) for (int kx = 0; kx < 16; kx++)
            pin[(size_t)i * 768 + (c * 16 + ky) * 16 + kx] =
                img[((size_t)(py[i] * 16 + ky) * W + px[i] * 16 + kx) * 3 + c] / 255.0f * 2 - 1;
    }
    free(img);
    float *wc = malloc((size_t)E * 768 * 4);
    const float *w0 = (const float *)v->pe0->data, *w1 = (const float *)v->pe1->data, *pb = (const float *)v->pb->data;
    for (size_t i = 0; i < (size_t)E * 768; i++) wc[i] = w0[i] + w1[i];
    // learned positions: 48x48 grid, bilinear with aligned corners to PX x PY (ggml_interpolate), plus the conv bias
    const float *pe = (const float *)v->pos->data;
    float sx = PX > 1 ? (float)(PX - 1) / 47 : (float)PX / 48, sy = PY > 1 ? (float)(PY - 1) / 47 : (float)PY / 48;
    for (int i = 0; i < N; i++) {
        float fy = PY == 48 ? py[i] : py[i] / sy, fx = PX == 48 ? px[i] : px[i] / sx;
        int y0 = (int)floorf(fy), x0 = (int)floorf(fx), y1 = y0 + 1 < 48 ? y0 + 1 : 47, x1 = x0 + 1 < 48 ? x0 + 1 : 47;
        if (y0 > 47) y0 = 47;
        if (x0 > 47) x0 = 47;
        float dy = fminf(fmaxf(fy - y0, 0), 1), dx = fminf(fmaxf(fx - x0, 0), 1);
        const float *a = pe + (y0 * 48 + x0) * E, *b = pe + (y0 * 48 + x1) * E, *c = pe + (y1 * 48 + x0) * E, *d = pe + (y1 * 48 + x1) * E;
        for (int e = 0; e < E; e++)
            x[(size_t)i * E + e] = pb[e] + a[e] * (1 - dx) * (1 - dy) + b[e] * dx * (1 - dy) + c[e] * (1 - dx) * dy + d[e] * dx * dy;
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, E, 768, 1, pin, 768, wc, 768, 1, x, E);
    free(wc);
    // rope tables: pair k of a head turns by row * f^k (k < 18) or column * f^(k - 18), f = 10000^(-2/36)
    float *cs = malloc((size_t)N * 36 * 2 * 4);
    for (int i = 0; i < N; i++) {
        float th_y = (float)py[i], th_x = (float)px[i], sc = powf(10000, -2.0f / 36);
        for (int k = 0; k < 36; k++) {
            if (k == 18) th_x = (float)px[i];
            float th = k < 18 ? th_y : th_x;
            cs[(i * 36 + k) * 2] = cosf(th); cs[(i * 36 + k) * 2 + 1] = sinf(th);
            if (k < 18) th_y *= sc; else th_x *= sc;
        }
    }
    float scale = 1 / sqrtf((float)D);
    for (int il = 0; il < v->NL; il++) {
        vblock *l = &v->L[il];
        layernorm(&l->ln1, x, t, N, E, v->eps);
        linear(&l->qkv, t, qkv, N);
        dispatch_apply((size_t)N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            for (int hh = 0; hh < 2 * NH; hh++) {   // q heads, then k heads
                float *r = qkv + i * 3 * E + hh * D;
                for (int k = 0; k < 36; k++) {
                    float c = cs[(i * 36 + k) * 2], s = cs[(i * 36 + k) * 2 + 1], a = r[k], b = r[k + 36];
                    r[k] = a * c - b * s; r[k + 36] = a * s + b * c;
                }
            }
        });
        for (int hh = 0; hh < NH; hh++) {   // softmax(q k^T / sqrt(D)) v, every patch sees every patch
            const float *q = qkv + hh * D, *k = qkv + E + hh * D, *vv = qkv + 2 * E + hh * D;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, N, D, scale, q, 3 * E, k, 3 * E, 0, S, N);
            dispatch_apply((size_t)N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
                float *r = S + i * N, mx = -INFINITY, sum = 0;
                for (int j = 0; j < N; j++) mx = fmaxf(mx, r[j]);
                for (int j = 0; j < N; j++) sum += r[j] = expf(r[j] - mx);
                for (int j = 0; j < N; j++) r[j] /= sum;
            });
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, D, N, 1, S, N, vv, 3 * E, 0, t + hh * D, E);
        }
        linear(&l->out, t, qkv, N);
        for (size_t i = 0; i < (size_t)N * E; i++) x[i] += qkv[i];
        layernorm(&l->ln2, x, t, N, E, v->eps);
        linear(&l->up, t, ff, N);
        gelu(ff, (size_t)N * v->FF);
        linear(&l->down, ff, t, N);
        for (size_t i = 0; i < (size_t)N * E; i++) x[i] += t[i];
    }
    layernorm(&v->post, x, t, N, E, v->eps);
    int M = N / 4;   // merge: the 4 patches of a window are consecutive rows, so t is already [M][4E]
    float *mid = qkv, *out = malloc((size_t)M * v->n_out * 4);
    linear(&v->mm0, t, mid, M);
    gelu(mid, (size_t)M * 4 * E);
    if (out) linear(&v->mm2, mid, out, M);
    free(x); free(t); free(qkv); free(ff); free(S); free(py); free(px); free(cs);
    *nxo = MX; *nyo = MY;
    return out;
}
