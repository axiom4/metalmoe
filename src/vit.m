// Image encoders on Metal, one code for four: Qwen4's, Mistral 5's, Inkling 2's and Muse Glimmer 1.5's. Same graphs as
// llama.cpp tools/mtmd/models/{qwen3vl,pixtral,inkling2v,muse-glimmer}.cpp: patches of P x P pixels, pre-norm blocks (2D rope;
// every patch attends every patch, or its window), 2 x 2 patches merged into a cell, two or three layers up to the model's
// embedding.
//               pixels             positions       norms, biases     FFN      attention
//   Qwen4       resized (cubic)    rope, learned   LayerNorm, all    GELU     all
//   Mistral 5   resized (cubic)    rope            RMS, none         SwiGLU   all
//   Inkling 2   as they are        rope, learned   LayerNorm, all    GELU     all; a class row first; a scale per output
//   Glimmer     resized (Lanczos)  rope, learned   LayerNorm, all    GELU     windows of 32 x 32, all in every 4th block
// The memory belongs to the language model: the weights are wired one block at a time, the scratch lasts one picture.
#include "vit.h"
#include "metal_pass.h"
#include "vision.h"
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define VT 2048     // rows encoded at once (as queries, for the attention)
#define SIDE 1540   // Mistral 5: pixels of a picture's longest side
#define WIN 32      // side of Glimmer's windows, in patches

// projector type, token of a cell, pixels per side of a patch, side of the learned positions' grid (0: none)
static const struct { const char *proj, *cell; int P, grid; } KIND[] = {
    [VIT_QWEN4] = { "qwen3vl_merger", "<|image_pad|>", 16, 48 },
    [VIT_MISTRAL5] = { "pixtral", "[IMG]", 14, 0 },
    [VIT_INKLING2] = { "inkling2v", "<|unused_200054|>", 20, 32 },
    [VIT_GLIMMER] = { "muse-glimmer-1.5", "<|patch|>", 14, 32 },
};
typedef struct { uint32_t w, b; } vec2;   // a weight and a bias in S
typedef struct { W q, k, v, o, gate, up, down; vec2 ln1, ln2, sa, sf; uint32_t bq, bk, bv, bup; } vit_layer;   // sa, sf: scale and bias of the attention's and the FFN's output

struct vit {
    gguf f; gpu g;                     // g: the engine's device, queue and pipelines
    int type, n_layer, E, FF, H, LE;   // blocks, embedding, FFN width, heads; embedding of the language model
    float eps, base, mean[3], std[3];
    float *patch; const float *pos, *cls[2];   // patch: [pixel][E], transposed: the sums vectorize
    const float *bpatch, *bout;        // Qwen4: biases of the patches and of the cells' rows
    vit_layer l[MAX_LAYERS]; vec2 pre, post; W mm[3]; uint32_t bmm;   // bmm: bias of mm[0]
    uint32_t zero, one; size_t s_top; float *s_tmp;
    int32_t cell; float *row; int n_row, i_row;   // rows of the next cells: [n_row][LE], those before i_row used
};

static void need(int ok, const char *what) { if (!ok) { fprintf(stderr, "bad image encoder: %s\n", what); exit(1); } }

// ---------------------------------------------------------------- picture -> pixels
static int env_int(const char *k, int def) { const char *s = getenv(k); return s && atoi(s) > 0 ? atoi(s) : def; }
void vit_size(int type, int w, int h, int *nx, int *ny) {
    int S = 2 * KIND[type].P, most = env_int("METALMOE_IMG_MAX_TOKENS", type == VIT_QWEN4 ? 1024 : VIT_MAX_CELLS), bx = 0, by = 0;
    if (w < 1) w = 1;
    if (h < 1) h = 1;
    if (type == VIT_MISTRAL5) {
        double r = (w > h ? w : h) / (double)SIDE;
        if (r > 1) w = (int)nearbyint(w / r), h = (int)nearbyint(h / r);
        bx = ((w > 1 ? w : 1) + S - 1) / S; by = ((h > 1 ? h : 1) + S - 1) / S;
    } else if (type == VIT_QWEN4) {   // mtmd's calc_size_preserved_ratio: the nearest multiples (half to even), then the two bounds
        int least = env_int("METALMOE_IMG_MIN_TOKENS", 8); float r;
        bx = (int)fmaxf(nearbyintf((float)w / S), 1); by = (int)fmaxf(nearbyintf((float)h / S), 1);
        if ((long)bx * by > most) r = sqrtf((float)h * w / (most * S * S)), bx = (int)fmaxf(floorf(w / r / S), 1), by = (int)fmaxf(floorf(h / r / S), 1);
        else if ((long)bx * by < least) r = sqrtf((float)(least * S * S) / ((float)h * w)), bx = (int)ceilf(w * r / S), by = (int)ceilf(h * r / S);
    } else if (type == VIT_INKLING2) {
        bx = (w + S - 1) / S; by = (h + S - 1) / S;
        if ((long)bx * by > most) {   // the model takes any size: this only bounds the cells, as mtmd's calc_size_preserved_ratio
            bx = (int)roundf((float)w / S); by = (int)roundf((float)h / S);
            if ((long)bx * by > most) { float r = sqrtf((float)h * w / ((float)most * S * S)); bx = (int)floorf(w / r / S); by = (int)floorf(h / r / S); }
            if (bx < 1) bx = 1;
            if (by < 1) by = 1;
            if ((long)bx * by > most) { if (bx > by) bx = most / by; else by = most / bx; }
        }
    } else {   // the grid nearest to the picture's proportions among those just below and above its size
        double y = (double)h / S, x = (double)w / S, ratio = x / y, best = 0;
        if (x * y > most) y = sqrt(most / ratio), x = y * ratio;
        for (int i = 0; i < 4; i++) {
            int cy = (int)(i & 2 ? ceil(y) : floor(y)), cx = (int)(i & 1 ? ceil(x) : floor(x));
            if (cy < 1 || cx < 1 || (long)cx * cy > most) continue;
            double d = fabs((double)cy / cx - (double)h / w);
            if (!bx || d < best || (d == best && cx * cy > bx * by)) bx = cx, by = cy, best = d;
        }
        if (!bx) bx = x < 1 ? 1 : (int)lround(x), by = y < 1 ? 1 : (int)lround(y);
    }
    *nx = bx; *ny = by;
}
typedef struct { int i[4]; float w[4]; } tap;
static tap *taps(int in, int out) {   // cubic, a = -0.75, four source pixels whatever the scale, as OpenCV
    tap *t = malloc(out * sizeof *t); const float a = -0.75f;
    for (int i = 0; t && i < out; i++) {
        float p = (float)((i + 0.5) * ((double)in / out) - 0.5), x = p - floorf(p), y = 1 - x;
        for (int j = 0; j < 4; j++) { int k = (int)floorf(p) + j - 1; t[i].i[j] = k < 0 ? 0 : k < in ? k : in - 1; }
        t[i].w[0] = a * x * y * y; t[i].w[1] = ((a + 2) * x - (a + 3)) * x * x + 1; t[i].w[2] = ((a + 2) * y - (a + 3)) * y * y + 1;
        t[i].w[3] = 1 - t[i].w[0] - t[i].w[1] - t[i].w[2];
    }
    return t;
}
// RGB8 rows as the pixels of nx x ny patches, patch (x, y) at at[y * nx + x]: [patch][channel][row][column], normalised
static float *pixels(const vit *v, const uint8_t *rgb, int w, int h, int nx, int ny, const int32_t *at) {
    int P = KIND[v->type].P, gw = nx * P, gh = ny * P, cubic = v->type == VIT_MISTRAL5;
    tap *tx = cubic ? taps(w, gw) : NULL, *ty = cubic ? taps(h, gh) : NULL;
    uint8_t *fit = !cubic && (v->type != VIT_INKLING2 || w > gw || h > gh) ? vision_resample(rgb, w, h, gw, gh, v->type == VIT_GLIMMER) : NULL;
    const uint8_t *src = fit ? fit : rgb; int sw = fit ? gw : w, sh = fit ? gh : h;
    float *o = malloc((size_t)gw * gh * 3 * sizeof *o);
    if (o && (!cubic || (tx && ty))) dispatch_apply(ny, DISPATCH_APPLY_AUTO, ^(size_t py) {
        for (int y = (int)py * P; y < ((int)py + 1) * P; y++) for (int x = 0; x < gw; x++) {
            float p[3] = { 0 };
            if (cubic) for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) {
                const uint8_t *s = src + ((size_t)ty[y].i[j] * sw + tx[x].i[i]) * 3; float k = tx[x].w[i] * ty[y].w[j];
                for (int c = 0; c < 3; c++) p[c] += s[c] * k;
            }
            else for (int c = 0; c < 3; c++) p[c] = x < sw && y < sh ? src[((size_t)y * sw + x) * 3 + c] : -1;   // Inkling 2: past the picture
            for (int c = 0; c < 3; c++) o[(((size_t)at[py * nx + x / P] * 3 + c) * P + y % P) * P + x % P] = (p[c] / 255 - v->mean[c]) / v->std[c];
        }
    });
    else { free(o); o = NULL; }
    free(tx); free(ty); free(fit);
    return o;
}
// the patches' embeddings x [nx * ny][E]: their pixels through the convolution, and the learned positions, bilinear
static void embed(const vit *v, const float *px, float *x, int nx, int ny, const int32_t *at) {
    int P = KIND[v->type].P, G = KIND[v->type].grid, E = v->E, VIN = 3 * P * P;
    dispatch_apply((size_t)nx * ny, DISPATCH_APPLY_AUTO, ^(size_t n) {
        float *o = x + (size_t)at[n] * E; const float *in = px + (size_t)at[n] * VIN;
        if (v->bpatch) memcpy(o, v->bpatch, E * sizeof *o); else memset(o, 0, E * sizeof *o);
        for (int k = 0; k < VIN; k++) for (int e = 0; e < E; e++) o[e] += in[k] * v->patch[(size_t)k * E + e];
        if (!v->pos) return;
        float fy = fmaxf((n / nx + 0.5f) * G / ny - 0.5f, 0), fx = fmaxf((n % nx + 0.5f) * G / nx - 0.5f, 0);
        if (v->type == VIT_QWEN4) fy = (n / nx) / ((ny - 1) / (G - 1.0f)), fx = (n % nx) / ((nx - 1) / (G - 1.0f));   // corner on corner
        int y0 = (int)fy, y1 = y0 + 1 < G ? y0 + 1 : y0, x0 = (int)fx, x1 = x0 + 1 < G ? x0 + 1 : x0;
        const float b = fy - y0, a = fx - x0, *p = v->pos + (size_t)(y0 * G + x0) * E, *q = v->pos + (size_t)(y0 * G + x1) * E,
                    *r = v->pos + (size_t)(y1 * G + x0) * E, *s = v->pos + (size_t)(y1 * G + x1) * E;
        for (int e = 0; e < E; e++) o[e] += (1 - b) * ((1 - a) * p[e] + a * q[e]) + b * ((1 - a) * r[e] + a * s[e]);
    });
}

// ---------------------------------------------------------------- pixels -> cells
static void map_block(vit *v, gpu *g, const char *prefix) {   // the matrices so named, in place of those mapped before; NULL: none
    for (int i = 0; i < g->nch; i++) [g->ch[i].buf release];
    g->nch = 0;
    const gtensor *ts[16]; int n = 0;
    for (uint64_t i = 0; prefix && i < v->f.n_tensors && n < 16; i++) if (v->f.t[i].ne[1] > 1 && !strncmp(v->f.t[i].name, prefix, strlen(prefix))) ts[n++] = &v->f.t[i];
    map_tensors(g, &v->f, ts, n);
}
static void norm(pass *b, uint32_t x, uint32_t y, vec2 w) {
    vit *v = b->m;
    if (v->type == VIT_MISTRAL5) { rmsn(b, v->E, x, y, v->E, w.w, v->eps); return; }
    M5LN p = { .n = v->E, .x_off = x, .y_off = y, .w_off = w.w, .b_off = w.b, .eps = v->eps };
    bind(b, 0, b->g->act); bind(b, 1, b->g->S); ARGS(b, 2, p);
    run(b, b->g->m5_ln, b->T, 256);
}
static void rows(pass *b, kpipe k, VACT p) {
    p.T = b->T;
    bind(b, 0, b->g->act); bind(b, 1, b->g->S); ARGS(b, 2, p);
    grid(b, k, (size_t)p.T * p.n);
}
static void gelu(pass *b, uint32_t x, uint32_t n, uint32_t bias) { rows(b, b->g->vit_gelu, (VACT){ .n = n, .x_off = x, .b_off = bias, .exact = ((vit *)b->m)->type == VIT_INKLING2 || ((vit *)b->m)->type == VIT_GLIMMER }); }
static void add(pass *b, uint32_t x, uint32_t a, vec2 o) { rows(b, b->g->vit_add, (VACT){ .n = ((vit *)b->m)->E, .x_off = x, .a_off = a, .w_off = o.w, .b_off = o.b }); }

float *vit_encode(vit *v, const uint8_t *rgb, int w, int h, int *cx, int *cy) {
    if (!v || w < 1 || h < 1) return NULL;
    vit_size(v->type, w, h, cx, cy);
    int nx = 2 * *cx, ny = 2 * *cy, cls = v->cls[0] != NULL, N = nx * ny + cls, C = N / 4, E = v->E, FF = v->FF, D = E / v->H, LE = v->LE;
    int win = v->type == VIT_GLIMMER ? WIN : N, rope = v->type == VIT_QWEN4 || v->type == VIT_MISTRAL5, T = N < VT ? N : VT, nw = 0, bad = 0;   // rope: Qwen4's and Mistral 5's, row first and from 0
    gpu g = v->g; g.nch = 0;
    // The rows of x: the class row, then the patches, window by window. at: the row of patch (x, y), less the class row; cut: the
    // first row of every window; in I, every row's coordinates and the four patches of every cell.
    size_t ti = 0, top = 0;
    uint32_t i_at = region(&ti, (size_t)2 * N), i_cell = region(&ti, (size_t)4 * C);
    int32_t *at = malloc((size_t)nx * ny * sizeof *at); int *cut = malloc(((size_t)(nx / win + 1) * (ny / win + 1) + 1) * sizeof *cut);
    g.I = [g.dev newBufferWithLength:ti * 4 options:MTLResourceStorageModeShared];
    if (!at || !cut || !g.I) { free(at); free(cut); [g.I release]; return NULL; }
    int32_t *I = g.I.contents; int r0 = 0;
    I[i_at] = I[i_at + 1] = 0;
    for (int wy = 0; wy < ny; wy += win) for (int wx = 0; wx < nx; wx += win) {
        cut[nw++] = r0;
        for (int y = wy; y < ny && y < wy + win; y++) for (int x = wx; x < nx && x < wx + win; x++) {
            int r = r0 + cls; at[y * nx + x] = r0++;
            I[i_at + 2 * r] = rope ? y : x + 1; I[i_at + 2 * r + 1] = rope ? x : y + 1;
            I[i_cell + 4 * (y / 2 * *cx + x / 2) + 2 * (y % 2) + x % 2] = r;
        }
    }
    cut[nw] = r0;
    // x: the rows; t, a: one slice of them; q, k, v as half for the attention
    int gated = v->l[0].gate.d != NULL, wa = 4 * E > FF * (1 + gated) ? 4 * E : FF * (1 + gated), wt = E;
    for (int i = 0; i < 3 && v->mm[i].d; i++) { int n = (int)v->mm[i].ne1; if (n > wa) wa = n; if (i != 1 && n > wt && i + 1 < 3 && v->mm[i + 1].d) wt = n; }
    uint32_t x = region(&top, (size_t)N * E), t = region(&top, (size_t)T * wt), a = region(&top, (size_t)T * wa), o = region(&top, (size_t)C * LE);
    id<MTLBuffer> q[3];
    for (int i = 0; i < 3; i++) bad |= !(q[i] = [g.dev newBufferWithLength:(size_t)N * E * 2 options:MTLResourceStorageModePrivate]);
    g.act = [g.dev newBufferWithLength:top * 4 options:MTLResourceStorageModeShared]; g.xh = [g.dev newBufferWithLength:(size_t)T * wa * 2 options:MTLResourceStorageModePrivate];
    float *px = pixels(v, rgb, w, h, nx, ny, at), *out = malloc((size_t)C * LE * sizeof *out);
    if (!px || !out || !g.act || !g.xh) bad = 1;
    if (!bad) {
        float *y = (float *)g.act.contents + x;
        for (int e = 0; cls && e < E; e++) y[e] = v->cls[0][e] + v->cls[1][e];
        embed(v, px, y + cls * E, nx, ny, at);
    }
    free(px);
    kpipe fa = D == 64 ? g.fa_d64 : D == 72 ? g.fa_d72 : D == 96 ? g.fa_d96 : g.fa_d128;
    for (int il = 0; !bad && il <= v->n_layer; il++) @autoreleasepool {   // a command buffer each; the last one: the merger
        const vit_layer *l = &v->l[il]; char name[32];
        snprintf(name, sizeof name, il < v->n_layer ? "v.blk.%d." : "mm.", il); map_block(v, &g, name);
        pass b = { .m = v, .g = &g, .cb = [g.cq commandBuffer] };
        open_enc(&b);
        #define SLICES(n) for (int r = 0; r < (n) && (b.T = (n) - r < T ? (n) - r : T); r += T)
        if (!il && v->pre.w != v->one) SLICES(N) norm(&b, x + r * E, x + r * E, v->pre);
        if (il == v->n_layer) {
            if (v->post.w != v->one) SLICES(N) norm(&b, x + r * E, x + r * E, v->post);
            SLICES(C) {
                VIT p = { .T = b.T, .r0 = r, .E = E, .x_off = x, .y_off = a, .cell_off = i_cell, .cat = v->type == VIT_QWEN4 || v->type == VIT_INKLING2 };
                bind(&b, 0, g.act); bind(&b, 1, g.I); ARGS(&b, 2, p); grid(&b, g.vit_fold, (size_t)b.T * 4 * E);
                for (int i = 0; i < 3 && v->mm[i].d; i++) {   // from a to t, to a, and so on; GELU between two layers, but for Mistral 5's first
                    int last = i == 2 || !v->mm[i + 1].d; uint32_t to = last ? o + r * LE : i % 2 ? a : t;
                    matmul(&b, &v->mm[i], i % 2 ? t : a, to, 0, 0);
                    if (!last && (i || v->type != VIT_MISTRAL5)) gelu(&b, to, (uint32_t)v->mm[i].ne1, i ? v->zero : v->bmm);
                }
            }
        } else {
            // the windows, or slices of all the rows: each is encoded whole, T <= VT rows
            int part = win < N && (il + 1) % 4 && il + 1 < v->n_layer, n = part ? nw : (N + T - 1) / T;
            #define PARTS for (int i = 0, r; i < n && (r = part ? cut[i] : i * T, b.T = part ? cut[i + 1] - r : N - r < T ? N - r : T); i++)
            PARTS {
                uint32_t k = a + (uint32_t)b.T * E, vv = k + (uint32_t)b.T * E;
                norm(&b, x + r * E, t, l->ln1);
                par_begin(&b); matmul(&b, &l->q, t, a, 0, 0); matmul(&b, &l->k, t, k, 0, 0); matmul(&b, &l->v, t, vv, 0, 0); par_end(&b);
                VIT p = { .T = b.T, .r0 = r, .H = v->H, .D = D, .q_off = a, .k_off = k, .v_off = vv, .bq = l->bq, .bk = l->bk, .bv = l->bv,
                          .at_off = i_at, .split = v->type == VIT_QWEN4, .base = v->base, .shift = v->type == VIT_MISTRAL5 ? 2 : 0 };
                bind(&b, 0, g.act); bind(&b, 1, g.S); bind(&b, 2, g.I); ARGS(&b, 3, p); bind(&b, 4, q[1]); bind(&b, 5, q[2]);
                [b.e setBuffer:q[0] offset:(size_t)r * E * 2 atIndex:6];
                grid(&b, g.vit_qkv, (size_t)b.T * E / 2);
            }
            PARTS {
                size_t keys = part ? (size_t)r * E * 2 : 0;
                uint32_t u = a + (uint32_t)b.T * FF;
                ATT p = { .D = D, .NH = v->H, .NKV = v->H, .T = b.T, .gate_off = NONE, .att_off = t, .kpool = 1, .n_key = part ? b.T : N };
                bind(&b, 0, g.act); [b.e setBuffer:q[1] offset:keys atIndex:1]; [b.e setBuffer:q[2] offset:keys atIndex:2]; ARGS(&b, 3, p);
                [b.e setBuffer:q[0] offset:(size_t)r * E * 2 atIndex:4]; bind(&b, 5, g.act);
                run(&b, fa, (NSUInteger)(b.T + 31) / 32 * v->H, 128);
                matmul(&b, &l->o, t, a, 0, 0); add(&b, x + r * E, a, l->sa);
                norm(&b, x + r * E, t, l->ln2);
                if (gated) {
                    par_begin(&b); matmul(&b, &l->gate, t, a, 0, 0); matmul(&b, &l->up, t, u, 0, 0); par_end(&b);
                    IRES s = { .T = b.T, .E = FF, .cur_off = a, .a_off = u };
                    bind(&b, 0, g.act); ARGS(&b, 1, s); grid(&b, g.ds_silu, (size_t)b.T * FF);
                } else { matmul(&b, &l->up, t, a, 0, 0); gelu(&b, a, FF, l->bup); }
                matmul(&b, &l->down, a, t, 0, 0); add(&b, x + r * E, t, l->sf);
            }
            #undef PARTS
        }
        #undef SLICES
        bad = cb_run(&b, "image encoder");
    }
    if (!bad) memcpy(out, (float *)g.act.contents + o, (size_t)C * LE * 4);
    else free(out), out = NULL;
    for (size_t i = 0; out && v->bout && i < (size_t)C * LE; i++) out[i] += v->bout[i % LE];
    map_block(v, &g, NULL);
    for (int i = 0; i < 3; i++) [q[i] release];
    [g.act release]; [g.xh release]; [g.I release];
    free(at); free(cut);
    return out;
}

// ---------------------------------------------------------------- rows for the language model
int vit_add(vit *v, float *embd, int from, int to) {
    int n = to - from;
    float *a = realloc(v->row, (size_t)(v->n_row + n) * v->LE * sizeof *a);
    if (a) v->row = a, memcpy(a + (size_t)v->n_row * v->LE, embd + (size_t)from * v->LE, (size_t)n * v->LE * sizeof *a), v->n_row += n;
    free(embd);
    return a ? 0 : -1;
}
void vit_clear(vit *v) { if (v) free(v->row), v->row = NULL, v->n_row = v->i_row = 0; }
int vit_take(vit *v, const int32_t *tok, int T, float *x, size_t stride) {
    int n = 0;
    for (int t = 0; v && t < T && v->i_row < v->n_row; t++)
        if (tok[t] == v->cell) memcpy(x + t * stride, v->row + (size_t)v->i_row++ * v->LE, v->LE * sizeof *x), n++;
    return n;
}
void vit_untake(vit *v, int n) { if (v) v->i_row -= n; }

// ---------------------------------------------------------------- setup
static const gkv *key(const vit *v, const char *k) { const gkv *x = gguf_find(&v->f, k); need(x != NULL, k); return x; }
static int ku(const vit *v, const char *k) { const gkv *x = key(v, k); need(x->type != GT_ARR && x->type != GT_STR && x->type != GT_F32 && x->type != GT_F64 && x->v.u < 1u << 30, k); return (int)x->v.u; }
static char *full(char s[96], int il, const char *name) {   // the name of a tensor of block il; il < 0: name is whole
    if (il < 0) snprintf(s, 96, "%s", name); else snprintf(s, 96, "v.blk.%d.%s", il, name);
    return s;
}
static W mat(const vit *v, int il, const char *name, int64_t ne0, int64_t ne1) {   // a matrix; ne1 0: of any number of rows
    char s[96]; const gtensor *t = gguf_tensor(&v->f, full(s, il, name));
    need(t && (int64_t)t->ne[0] == ne0 && (!ne1 || (int64_t)t->ne[1] == ne1) && t->ne[2] == 1 && row_bytes(t->type, ne0) &&
         ne0 % 16 == 0 && row_bytes(t->type, ne0) * 256 == row_bytes(t->type, 256) * ne0, s);   // whole blocks, half chunks at least
    wtype(t->type);   // one the GPU cannot multiply stops the start, not the first picture
    return (W){ t->data, t->type, ne0, t->ne[1], 1 };
}
static const float *raw(const vit *v, const char *name, uint64_t n) {   // an f32 tensor of n values, read from the file
    const gtensor *t = gguf_tensor(&v->f, name);
    need(t && t->type == T_F32 && t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3] == n, name);
    return (const float *)t->data;
}
// a vector, copied to S: its offset. If the file has not got it: none, or, NONE, an error
static uint32_t vec(vit *v, int il, const char *name, int n, uint32_t none) {
    char s[96];
    if (!gguf_tensor(&v->f, full(s, il, name)) && none != NONE) return none;
    uint32_t o = region(&v->s_top, n);
    if (!(v->s_tmp = realloc(v->s_tmp, v->s_top * 4))) abort();
    memcpy(v->s_tmp + o, raw(v, s, n), n * 4);
    return o;
}
vit *vit_load(const gpu *eng, const char *path, int type, const tokenizer *tok, int LE) {
    vit *v = calloc(1, sizeof *v);
    if (!v || gguf_open(&v->f, path)) { fprintf(stderr, "cannot open %s\n", path); free(v); return NULL; }
    #define V "clip.vision."
    const gkv *pt = gguf_find(&v->f, "clip.projector_type"), *me = key(v, V "image_mean"), *sd = key(v, V "image_std"), *ep = key(v, V "attention.layer_norm_epsilon"), *fb = gguf_find(&v->f, "clip.rope.freq_base");
    if (!pt) pt = key(v, V "projector_type");
    const char *want = KIND[type].proj; int P = KIND[type].P, VIN = 3 * P * P;
    if (pt->type != GT_STR || pt->v.s.n != strlen(want) || memcmp(pt->v.s.s, want, pt->v.s.n)) { fprintf(stderr, "%s: the projector of this model's image encoder is %s\n", path, want); exit(1); }
    need(me->type == GT_ARR && me->v.a.et == GT_F32 && me->v.a.n == 3 && sd->type == GT_ARR && sd->v.a.et == GT_F32 && sd->v.a.n == 3 && ep->type == GT_F32, "image_mean, image_std, epsilon");
    memcpy(v->mean, me->v.a.p, 12); memcpy(v->std, sd->v.a.p, 12);
    int E = v->E = ku(v, V "embedding_length"), FF = v->FF = ku(v, V "feed_forward_length"), H = v->H = ku(v, V "attention.head_count");
    v->type = type; v->LE = LE; v->n_layer = ku(v, V "block_count"); v->eps = (float)ep->v.f; v->base = fb ? (float)fb->v.f : 10000;
    need(H > 0 && E > 0 && E % H == 0 && (E / H == 64 || E / H == 72 || E / H == 96 || E / H == 128) && FF > 0 && v->n_layer > 0 && v->n_layer < MAX_LAYERS &&
         ku(v, V "patch_size") == P && ku(v, V "spatial_merge_size") == 2 && (type != VIT_MISTRAL5 || ku(v, V "preproc_image_size") == SIDE), "sizes");
    #undef V
    v->zero = region(&v->s_top, E > FF ? E : FF); v->one = region(&v->s_top, E);   // where the file has no bias or no scale
    if (!(v->s_tmp = calloc(v->s_top, 4))) abort();
    for (int e = 0; e < E; e++) v->s_tmp[v->one + e] = 1;
    if (!(v->patch = calloc((size_t)VIN * E, sizeof(float)))) abort();
    for (int i = 0; i < 1 + (type == VIT_GLIMMER || type == VIT_QWEN4); i++) {   // these two: one for each of two frames of a film, here twice the same picture
        const float *p = raw(v, i ? "v.patch_embd.weight.1" : "v.patch_embd.weight", (uint64_t)VIN * E);
        for (int e = 0; e < E; e++) for (int k = 0; k < VIN; k++) v->patch[(size_t)k * E + e] += p[(size_t)e * VIN + k];
    }
    if (KIND[type].grid) v->pos = raw(v, "v.position_embd.weight", (uint64_t)KIND[type].grid * KIND[type].grid * E);
    if (type == VIT_QWEN4) v->bpatch = raw(v, "v.patch_embd.bias", E), v->bout = raw(v, "mm.2.bias", LE);
    if (type == VIT_INKLING2) v->cls[0] = raw(v, "v.class_embd", E), v->cls[1] = raw(v, "v.class_position_embd.weight", E);
    int rms = type == VIT_MISTRAL5; uint32_t b0 = rms ? v->zero : NONE;   // the biases of the others must be there
    v->pre = type == VIT_QWEN4 ? (vec2){ v->one, v->zero } : (vec2){ vec(v, -1, "v.pre_ln.weight", E, NONE), vec(v, -1, "v.pre_ln.bias", E, b0) };
    v->post = type == VIT_INKLING2 ? (vec2){ v->one, v->zero } : (vec2){ vec(v, -1, rms ? "mm.input_norm.weight" : "v.post_ln.weight", E, NONE), vec(v, -1, "v.post_ln.bias", E, b0) };
    if (rms) v->mm[0] = mat(v, -1, "mm.patch_merger.weight", 4 * E, E), v->mm[1] = mat(v, -1, "mm.1.weight", E, LE), v->mm[2] = mat(v, -1, "mm.2.weight", LE, LE);
    else if (type == VIT_INKLING2) v->mm[0] = mat(v, -1, "mm.1.weight", 4 * E, 0), v->mm[1] = mat(v, -1, "mm.2.weight", v->mm[0].ne1, LE);
    else if (type == VIT_QWEN4) v->mm[0] = mat(v, -1, "mm.0.weight", 4 * E, 4 * E), v->mm[1] = mat(v, -1, "mm.2.weight", 4 * E, LE);
    else v->mm[0] = mat(v, -1, "mm.0.weight", 4 * E, 0), v->mm[1] = mat(v, -1, "mm.1.weight", v->mm[0].ne1, 0), v->mm[2] = mat(v, -1, "mm.2.weight", v->mm[1].ne1, LE);
    v->bmm = type == VIT_QWEN4 ? vec(v, -1, "mm.0.bias", 4 * E, NONE) : v->zero;
    for (int il = 0; il < v->n_layer; il++) {
        vit_layer *l = &v->l[il];
        if (type == VIT_QWEN4) {   // q, k and v, one after the other
            l->q = mat(v, il, "attn_qkv.weight", E, 3 * E); l->q.ne1 = E; l->k = l->v = l->q;
            l->k.d = (const uint8_t *)l->q.d + E * row_bytes(l->q.type, E); l->v.d = (const uint8_t *)l->k.d + E * row_bytes(l->q.type, E);
            l->bq = vec(v, il, "attn_qkv.bias", 3 * E, NONE); l->bk = l->bq + E; l->bv = l->bk + E;
        } else {
            l->q = mat(v, il, "attn_q.weight", E, E); l->k = mat(v, il, "attn_k.weight", E, E); l->v = mat(v, il, "attn_v.weight", E, E);
            l->bq = vec(v, il, "attn_q.bias", E, b0); l->bk = vec(v, il, "attn_k.bias", E, b0); l->bv = vec(v, il, "attn_v.bias", E, b0);
        }
        l->o = mat(v, il, "attn_out.weight", E, E);
        l->up = mat(v, il, "ffn_up.weight", E, FF); l->down = mat(v, il, "ffn_down.weight", FF, E);
        if (rms) l->gate = mat(v, il, "ffn_gate.weight", E, FF);
        l->bup = vec(v, il, "ffn_up.bias", FF, b0);
        l->ln1 = (vec2){ vec(v, il, "ln1.weight", E, NONE), vec(v, il, "ln1.bias", E, b0) };
        l->ln2 = (vec2){ vec(v, il, "ln2.weight", E, NONE), vec(v, il, "ln2.bias", E, b0) };
        uint32_t s0 = type == VIT_INKLING2 ? NONE : v->one;
        l->sa = (vec2){ vec(v, il, "ls1.weight", E, s0), vec(v, il, "attn_out.bias", E, b0) };
        l->sf = (vec2){ vec(v, il, "ls2.weight", E, s0), vec(v, il, "ffn_down.bias", E, b0) };
        for (int i = 0; i < E; i++) v->s_tmp[l->sa.b + i] *= v->s_tmp[l->sa.w + i], v->s_tmp[l->sf.b + i] *= v->s_tmp[l->sf.w + i];   // the scale is on the bias too
    }
    v->cell = tok_find(tok, KIND[type].cell); need(v->cell >= 0, KIND[type].cell);
    v->g = *eng;
    v->g.S = [eng->dev newBufferWithBytes:v->s_tmp length:v->s_top * 4 options:MTLResourceStorageModeShared]; need(v->g.S != nil, "out of memory");
    free(v->s_tmp); v->s_tmp = NULL;
    return v;
}
