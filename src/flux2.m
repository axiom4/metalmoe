// FLUX.2 [klein] 4B on the GPU with MPSGraph (Apple's own kernels: matmuls, attention, convolutions).
// Each block of the transformer and each layer of the text encoder is a run of one graph with other weights: the graph is
// compiled once, and between two runs the GPU can draw the screen. The weights are half precision (Q8_0 is unpacked while loading);
// residual streams and norms are single, as half overflows there.
// FLUX 3 Image Klein (a dit that is a .safetensors file) has the same autoencoder, a Qwen3-VL-4B text encoder read from
// text_encoder/ beside it, other blocks and 16 flow-map steps; only the tokenizer comes from the Qwen3 GGUF.
#import <Foundation/Foundation.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include "flux2.h"
#include "gguf.h"
#include "json.h"
#include "quant.h"
#include "tokenizer.h"
#include <fcntl.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { E = 3072, HEADS = 24, HD = 128, FF = 9216, ND = 5, NS = 20, CH = 128, TE = 2560, TKV = 8, THEADS = 32, TFF = 9728, TL = 27, Z = 32, E3 = 3, NS3 = 28, TXT3 = 4096 };
typedef MPSGraph *G;
typedef MPSGraphTensor *T;
typedef MPSGraphTensorData *TD;
#define F32 MPSDataTypeFloat32
#define F16 MPSDataTypeFloat16
#define SH(...) @[__VA_ARGS__]

// A graph with its inputs and outputs in order; compiled at its first run with new sizes
typedef struct { G g; NSMutableArray<T> *in; NSArray<T> *out; } net;
typedef struct { uint8_t *p; size_t n; jv h; const uint8_t *d; } sft;   // a safetensors file, mapped
struct flux2 {
    id<MTLDevice> dev; id<MTLCommandQueue> q;
    gguf dit, enc; tokenizer *tok;
    int v3; sft vae, dit3, enc3[2];
    NSMutableDictionary<NSString *, TD> *w;      // the transformer's weights
    net dbl, sgl, head, tail, layer, part[E3];   // compiled for the sizes seen
    char *prompt; TD txt; int nt, layer_n;       // the last prompt, encoded, and its rows
};

// ---------- weights ----------
static TD data_new(flux2 *f, NSArray<NSNumber *> *shape, MPSDataType ty, void **p) {
    size_t n = ty == F16 ? 2 : 4;
    for (NSNumber *d in shape) n *= d.unsignedLongValue;
    id<MTLBuffer> b = [f->dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!b) return nil;
    *p = b.contents;
    TD d = [[[MPSGraphTensorData alloc] initWithMTLBuffer:b shape:shape dataType:ty] autorelease];
    [b release];
    return d;
}
static void to_half(const float *x, __fp16 *y, int64_t n) { for (int64_t i = 0; i < n; i++) y[i] = (__fp16)x[i]; }
static TD rows(flux2 *f, uint32_t type, const uint8_t *data, int out, int in) {   // out rows of in; out 0: a vector, single precision
    size_t rb = row_bytes(type, in);
    void *p; TD d = data_new(f, out ? SH(@(out), @(in)) : SH(@(in)), out ? F16 : F32, &p);
    if (!d || !rb) return nil;
    if (!out) { dequant_row(type, data, p, in); return d; }
    dispatch_apply((out + 63) / 64, DISPATCH_APPLY_AUTO, ^(size_t c) {
        float *x = malloc(in * sizeof *x); if (!x) abort();
        for (int r = (int)c * 64; r < out && r < ((int)c + 1) * 64; r++) { dequant_row(type, data + r * rb, x, in); to_half(x, (__fp16 *)p + (size_t)r * in, in); }
        free(x);
    });
    return d;
}
static TD weight(flux2 *f, const gguf *g, const char *name, int out, int in) {
    const gtensor *t = gguf_tensor(g, name);
    if (!t || t->ne[0] != (uint64_t)in || (t->ndim > 1 ? t->ne[1] : 1) != (uint64_t)(out ? out : 1) || t->ndim > 2) { fprintf(stderr, "flux2: tensor %s missing or of another size\n", name); return nil; }
    return rows(f, t->type, t->data, out, in);
}
static int st_open(sft *s, const char *path) {
    int fd = open(path, O_RDONLY); struct stat st; uint64_t n;
    if (fd < 0 || fstat(fd, &st) || st.st_size < 8) { perror(path); if (fd >= 0) close(fd); return -1; }
    s->n = st.st_size; s->p = mmap(NULL, s->n, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
    if (s->p == MAP_FAILED) { s->p = NULL; perror(path); return -1; }
    memcpy(&n, s->p, 8);
    if (n > s->n - 8 || jparse_all((const char *)s->p + 8, n, &s->h) || s->h.t != J_OBJ) { fprintf(stderr, "%s: not a safetensors file\n", path); return -1; }
    s->d = s->p + 8 + n;
    return 0;
}
// a BF16 or F32 tensor: its bytes, shape and element count; NULL: not there, or its offsets are wrong
static const uint8_t *st_find(const sft *s, const char *name, uint32_t *type, NSArray<NSNumber *> **shape, size_t *count) {
    const jv *t = s->p ? jget(&s->h, name) : NULL, *sh = t ? jget(t, "shape") : NULL, *of = t ? jget(t, "data_offsets") : NULL;
    const char *ty = t ? jgets(t, "dtype") : NULL;
    int half = ty && !strcmp(ty, "BF16"), f32 = ty && !strcmp(ty, "F32");
    if (!(half || f32) || !sh || !of || sh->n > 4 || of->n != 2) return NULL;
    size_t n = 1; NSMutableArray *a = [NSMutableArray array];
    for (int i = 0; i < sh->n; i++) {
        long d = atol(sh->a[i].s);
        if (d <= 0 || d > 1 << 20 || n > (1u << 30) / d) return NULL;
        n *= d; [a addObject:@(d)];
    }
    uint64_t from = strtoull(of->a[0].s, NULL, 10), to = strtoull(of->a[1].s, NULL, 10), lim = s->n - (s->d - s->p);
    if (from > to || to > lim || to - from != n * (half ? 2 : 4)) return NULL;
    *type = half ? T_BF16 : T_F32; *shape = a; *count = n;
    return s->d + from;
}
static TD st_weight(flux2 *f, const sft *s, int files, const char *name, int out, int in) {
    uint32_t type; NSArray<NSNumber *> *sh; size_t n; const uint8_t *d = NULL;
    for (int i = 0; i < files && !d; i++) d = st_find(&s[i], name, &type, &sh, &n);
    if (!d || n != (size_t)in * (out ? out : 1) || sh.lastObject.intValue != in) { fprintf(stderr, "flux2: tensor %s missing or of another size\n", name); return nil; }
    return rows(f, type, d, out, in);
}
static const float *vae_tensor(flux2 *f, NSString *name, NSArray<NSNumber *> **shape, size_t *count) {   // malloc'd
    uint32_t type; size_t n; const uint8_t *d = st_find(&f->vae, name.UTF8String, &type, shape, &n);
    if (!d) { fprintf(stderr, "flux2: autoencoder tensor %s missing\n", name.UTF8String); return NULL; }
    float *x = malloc(n * sizeof *x); if (!x) abort();
    dequant_row(type, d, x, n);
    if (count) *count = n;
    return x;
}

// ---------- graph helpers ----------
static T C(G g, double v) { return [g constantWithScalar:v dataType:F32]; }
static T cast(G g, T x, MPSDataType t) { return x.dataType == t ? x : [g castTensor:x toType:t name:nil]; }
static T add(G g, T a, T b) { return [g additionWithPrimaryTensor:a secondaryTensor:b name:nil]; }
static T sub(G g, T a, T b) { return [g subtractionWithPrimaryTensor:a secondaryTensor:b name:nil]; }
static T mul(G g, T a, T b) { return [g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil]; }
static T reshape(G g, T x, NSArray<NSNumber *> *s) { return [g reshapeTensor:x withShape:s name:nil]; }
static T slice(G g, T x, int dim, long at, long n) { return [g sliceTensor:x dimension:dim start:at length:n name:nil]; }
static T silu(G g, T x) { return mul(g, x, [g sigmoidWithTensor:x name:nil]); }
static T lin(G g, T x, T w) { return [g matrixMultiplicationWithPrimaryTensor:cast(g, x, w.dataType) secondaryTensor:[g transposeTensor:w dimension:0 withDimension:1 name:nil] name:nil]; }
static T rms(G g, T x, T scale, double eps) {   // over the last dimension
    x = cast(g, x, F32);
    T m = [g meanOfTensor:mul(g, x, x) axes:@[@-1] name:nil];
    return mul(g, mul(g, x, [g reciprocalSquareRootWithTensor:add(g, m, C(g, eps)) name:nil]), scale);
}
static T in(net *n, NSArray<NSNumber *> *shape, MPSDataType t) { T x = [n->g placeholderWithShape:shape dataType:t name:nil]; [n->in addObject:x]; return x; }
static net net_new(void) { return (net){ .g = [MPSGraph new], .in = [NSMutableArray new] }; }
static void net_end(net *n, NSArray<T> *out) { n->out = [out retain]; }
static void net_free(net *n) { [n->g release]; [n->in release]; [n->out release]; memset(n, 0, sizeof *n); }
static NSArray<TD> *net_run(flux2 *f, net *n, NSArray<TD> *in) {
    NSMutableDictionary *feed = [NSMutableDictionary dictionary];
    for (NSUInteger i = 0; i < in.count; i++) feed[n->in[i]] = in[i];
    MPSGraphTensorDataDictionary *r = [n->g runWithMTLCommandQueue:f->q feeds:feed targetTensors:n->out targetOperations:nil];
    NSMutableArray *a = [NSMutableArray array];
    for (T t in n->out) [a addObject:r[t]];
    return a;
}

// ---------- text encoder: Qwen3-4B, the states after its layers 9, 18 and 27 ----------
// rows [n, 2560]; padding after the text attends to the text only, as in the model's training
static T rotate_half(G g, T x, T cs, T sn) {   // [1, heads, n, 128]: the first and the second half of the dimensions are the pairs
    T a = slice(g, x, 3, 0, HD / 2), b = slice(g, x, 3, HD / 2, HD / 2);
    return [g concatTensors:@[sub(g, mul(g, a, cs), mul(g, b, sn)), add(g, mul(g, b, cs), mul(g, a, sn))] dimension:3 name:nil];
}
static net layer_net(int N) {
    net n = net_new(); G g = n.g;
    T x = in(&n, SH(@(N), @(TE)), F32), cs = in(&n, SH(@1, @1, @(N), @(HD / 2)), F32), sn = in(&n, SH(@1, @1, @(N), @(HD / 2)), F32), mask = in(&n, SH(@1, @1, @(N), @(N)), F32);
    T n1 = in(&n, SH(@(TE)), F32), wq = in(&n, SH(@(THEADS * HD), @(TE)), F16), wk = in(&n, SH(@(TKV * HD), @(TE)), F16), wv = in(&n, SH(@(TKV * HD), @(TE)), F16), wo = in(&n, SH(@(TE), @(THEADS * HD)), F16);
    T qn = in(&n, SH(@(HD)), F32), kn = in(&n, SH(@(HD)), F32), n2 = in(&n, SH(@(TE)), F32), wg = in(&n, SH(@(TFF), @(TE)), F16), wu = in(&n, SH(@(TFF), @(TE)), F16), wd = in(&n, SH(@(TE), @(TFF)), F16);
    #define W32(w) cast(g, w, F32)   // single precision here: one pass per prompt, and Qwen's activations are large
    T h = rms(g, x, n1, 1e-6);
    #define SPLIT(t, k) [g transposeTensor:reshape(g, t, SH(@1, @(N), @(k), @(HD))) dimension:1 withDimension:2 name:nil]
    T q = rotate_half(g, rms(g, SPLIT(lin(g, h, W32(wq)), THEADS), qn, 1e-6), cs, sn), k = rotate_half(g, rms(g, SPLIT(lin(g, h, W32(wk)), TKV), kn, 1e-6), cs, sn), v = SPLIT(lin(g, h, W32(wv)), TKV);
    #define REPEAT(t) reshape(g, [g broadcastTensor:reshape(g, t, SH(@1, @(TKV), @1, @(N), @(HD))) toShape:SH(@1, @(TKV), @(THEADS / TKV), @(N), @(HD)) name:nil], SH(@1, @(THEADS), @(N), @(HD)))
    T a = [g scaledDotProductAttentionWithQueryTensor:q keyTensor:REPEAT(k) valueTensor:REPEAT(v) maskTensor:mask scale:1 / sqrtf(HD) name:nil];
    a = reshape(g, [g transposeTensor:a dimension:1 withDimension:2 name:nil], SH(@(N), @(THEADS * HD)));
    x = add(g, x, lin(g, a, W32(wo)));
    h = rms(g, x, n2, 1e-6);
    x = add(g, x, lin(g, mul(g, silu(g, lin(g, h, W32(wg))), lin(g, h, W32(wu))), W32(wd)));
    net_end(&n, @[x]);
    return n;
}
static TD text_encode(flux2 *f, const char *prompt) {   // sets f->nt
    int cap = (int)strlen(prompt) + 64, max = f->v3 ? TXT3 : FLUX2_TXT;
    int32_t *id = malloc(cap * sizeof *id); if (!id) abort();
    // the prompt itself without control tokens: a "<|im_end|>" in it stays text
    int n = tok_encode(f->tok, "<|im_start|>user\n", 17, id, cap, 1);
    n += tok_encode(f->tok, prompt, (int)strlen(prompt), id + n, cap - n, 0);
    const char *end = f->v3 ? "<|im_end|>\n<|im_start|>assistant\n" : "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    int32_t e[32]; int ne = tok_encode(f->tok, end, (int)strlen(end), e, 32, 1);
    if (n + ne > max) n = max - ne;   // a longer prompt is cut, its end marks stay
    const gtensor *gemb = gguf_tensor(&f->enc, "token_embd.weight");
    int pad = tok_find(f->tok, "<|endoftext|>"), real = n + ne;
    int N = f->v3 ? (real + 79) / 80 * 80 : FLUX2_TXT; if (N > max) N = max;   // FLUX 3 pads to a multiple of 80
    uint32_t type = 0; const uint8_t *table = NULL; size_t vocab = 0;
    if (f->v3) {
        NSArray<NSNumber *> *sh; size_t count;
        for (int i = 0; i < 2 && !table; i++) table = st_find(&f->enc3[i], "model.language_model.embed_tokens.weight", &type, &sh, &count);
        if (table && sh.lastObject.intValue == TE) vocab = count / TE; else table = NULL;
    } else if (gemb && gemb->ne[0] == TE) { table = gemb->data; type = gemb->type; vocab = gemb->ne[1]; }
    if (!table || pad < 0 || ne <= 0) { free(id); return nil; }
    float *x, *cs, *sn, *m;
    TD X = data_new(f, SH(@(N), @(TE)), F32, (void **)&x), CS = data_new(f, SH(@1, @1, @(N), @(HD / 2)), F32, (void **)&cs), SN = data_new(f, SH(@1, @1, @(N), @(HD / 2)), F32, (void **)&sn), M = data_new(f, SH(@1, @1, @(N), @(N)), F32, (void **)&m);
    double theta = f->v3 ? 5e6 : 1e6;
    for (int i = 0; i < N; i++) {
        int32_t t = i < n ? id[i] : i < real ? e[i - n] : pad;
        if (t < 0 || (size_t)t >= vocab) { free(id); return nil; }
        dequant_row(type, table + t * row_bytes(type, TE), x + (size_t)i * TE, TE);
        int at = f->v3 && i >= real ? 1 : i;   // FLUX 3 puts its padding at position 1
        for (int d = 0; d < HD / 2; d++) { double a = at * pow(theta, -2.0 * d / HD); cs[i * HD / 2 + d] = cos(a); sn[i * HD / 2 + d] = sin(a); }
        for (int j = 0; j < N; j++) m[(size_t)i * N + j] = j <= i && j < real ? 0 : -1e9f;
    }
    free(id);
    if (f->layer_n != N) { if (f->layer.g) net_free(&f->layer); f->layer = layer_net(N); f->layer_n = N; }
    int layers = f->v3 ? 32 : TL, every = f->v3 ? 4 : 9, states = layers / every;
    float *out; TD O = data_new(f, SH(@(N), @(states * TE)), F32, (void **)&out);
    // the layer's weights in the graph's order, by their names in the GGUF and in the safetensors files
    static const struct { const char *s, *s3; int out, in; } W[] = { { "attn_norm", "input_layernorm", 0, TE }, { "attn_q", "self_attn.q_proj", THEADS * HD, TE }, { "attn_k", "self_attn.k_proj", TKV * HD, TE },
        { "attn_v", "self_attn.v_proj", TKV * HD, TE }, { "attn_output", "self_attn.o_proj", TE, THEADS * HD }, { "attn_q_norm", "self_attn.q_norm", 0, HD }, { "attn_k_norm", "self_attn.k_norm", 0, HD },
        { "ffn_norm", "post_attention_layernorm", 0, TE }, { "ffn_gate", "mlp.gate_proj", TFF, TE }, { "ffn_up", "mlp.up_proj", TFF, TE }, { "ffn_down", "mlp.down_proj", TE, TFF } };
    [X retain];
    for (int l = 0; l < layers; l++) @autoreleasepool {   // the weights are read again at each prompt: they are 6 to 9 GB
        NSMutableArray *a = [NSMutableArray arrayWithObjects:X, CS, SN, M, nil];
        for (size_t k = 0; k < sizeof W / sizeof *W; k++) {
            char s[96]; TD w;
            if (f->v3) { snprintf(s, sizeof s, "model.language_model.layers.%d.%s.weight", l, W[k].s3); w = st_weight(f, f->enc3, 2, s, W[k].out, W[k].in); }
            else { snprintf(s, sizeof s, "blk.%d.%s.weight", l, W[k].s); w = weight(f, &f->enc, s, W[k].out, W[k].in); }
            if (!w) { [X release]; return nil; }
            [a addObject:w];
        }
        TD y = [net_run(f, &f->layer, a)[0] retain];
        [X release]; X = y;
        if (l % every == every - 1) {
            float *t = malloc((size_t)N * TE * 4); if (!t) abort();
            [X.mpsndarray readBytes:t strideBytes:nil];
            for (int i = 0; i < N; i++) memcpy(out + ((size_t)i * states + l / every) * TE, t + (size_t)i * TE, TE * 4);
            free(t);
        }
    }
    [X release];
    f->nt = N;
    return O;
}

// ---------- transformer ----------
static T layer_norm(G g, T x) {
    T m = [g meanOfTensor:x axes:@[@-1] name:nil], d = sub(g, x, m);
    return mul(g, d, [g reciprocalSquareRootWithTensor:add(g, [g meanOfTensor:mul(g, d, d) axes:@[@-1] name:nil], C(g, 1e-6)) name:nil]);
}
static T part(G g, T mod, int i) { return slice(g, mod, 1, (long)i * E, E); }   // shift, scale, gate, shift, scale, gate
static T modulate(G g, T x, T mod, int i) { return cast(g, add(g, mul(g, layer_norm(g, x), add(g, part(g, mod, i + 1), C(g, 1))), part(g, mod, i)), F16); }
static T gated(G g, T x, T y, T mod, int i) { return add(g, x, mul(g, cast(g, y, F32), part(g, mod, i))); }
static T swiglu(G g, T x) { return mul(g, silu(g, slice(g, x, 1, 0, FF)), slice(g, x, 1, FF, FF)); }
static T rope(G g, T x, int n, T cs, T sn) {   // [1, heads, n, 128]: neighbouring dimensions are the pairs
    x = reshape(g, x, SH(@1, @(HEADS), @(n), @(HD / 2), @2));
    T a = slice(g, x, 4, 0, 1), b = slice(g, x, 4, 1, 1);
    return cast(g, reshape(g, [g concatTensors:@[sub(g, mul(g, a, cs), mul(g, b, sn)), add(g, mul(g, a, sn), mul(g, b, cs))] dimension:4 name:nil], SH(@1, @(HEADS), @(n), @(HD))), F16);
}
static void qkv(G g, T y, int n, T qn, T kn, T o[3]) {   // y [n, 3 * E]
    for (int i = 0; i < 3; i++) {
        o[i] = [g transposeTensor:reshape(g, slice(g, y, 1, (long)i * E, E), SH(@1, @(n), @(HEADS), @(HD))) dimension:1 withDimension:2 name:nil];
        if (i < 2) o[i] = rms(g, o[i], i ? kn : qn, 1e-6);
    }
}
static T attend(G g, T q, T k, T v, int n, T cs, T sn) {
    T a = [g scaledDotProductAttentionWithQueryTensor:rope(g, q, n, cs, sn) keyTensor:rope(g, k, n, cs, sn) valueTensor:cast(g, v, F16) scale:1 / sqrtf(HD) name:nil];
    return reshape(g, [g transposeTensor:a dimension:1 withDimension:2 name:nil], SH(@(n), @(E)));
}
#define ROPE_SHAPE(n) SH(@1, @1, @(n), @(HD / 2), @1)
static net double_net(int nt, int ni) {
    net n = net_new(); G g = n.g; int L = nt + ni;
    T x = in(&n, SH(@(L), @(E)), F32), cs = in(&n, ROPE_SHAPE(L), F32), sn = in(&n, ROPE_SHAPE(L), F32), mod[2], y[2], w[2][6], s[2][3], j[3];
    for (int i = 0; i < 2; i++) mod[i] = in(&n, SH(@1, @(6 * E)), F32);
    for (int i = 0; i < 2; i++) {   // text, picture
        w[i][0] = in(&n, SH(@(3 * E), @(E)), F16); w[i][1] = in(&n, SH(@(E), @(E)), F16); w[i][2] = in(&n, SH(@(HD)), F32); w[i][3] = in(&n, SH(@(HD)), F32);
        w[i][4] = in(&n, SH(@(2 * FF), @(E)), F16); w[i][5] = in(&n, SH(@(E), @(FF)), F16);
        y[i] = slice(g, x, 0, i ? nt : 0, i ? ni : nt);
        qkv(g, lin(g, modulate(g, y[i], mod[i], 0), w[i][0]), i ? ni : nt, w[i][2], w[i][3], s[i]);
    }
    for (int i = 0; i < 3; i++) j[i] = [g concatTensors:@[s[0][i], s[1][i]] dimension:2 name:nil];
    T a = attend(g, j[0], j[1], j[2], L, cs, sn);
    for (int i = 0; i < 2; i++) {
        y[i] = gated(g, y[i], lin(g, slice(g, a, 0, i ? nt : 0, i ? ni : nt), w[i][1]), mod[i], 2);
        y[i] = gated(g, y[i], lin(g, swiglu(g, lin(g, modulate(g, y[i], mod[i], 3), w[i][4])), w[i][5]), mod[i], 5);
    }
    net_end(&n, @[[g concatTensors:@[y[0], y[1]] dimension:0 name:nil]]);
    return n;
}
static net single_net(int L) {
    net n = net_new(); G g = n.g;
    T x = in(&n, SH(@(L), @(E)), F32), cs = in(&n, ROPE_SHAPE(L), F32), sn = in(&n, ROPE_SHAPE(L), F32), mod = in(&n, SH(@1, @(3 * E)), F32);
    T w1 = in(&n, SH(@(3 * E + 2 * FF), @(E)), F16), w2 = in(&n, SH(@(E), @(E + FF)), F16), qn = in(&n, SH(@(HD)), F32), kn = in(&n, SH(@(HD)), F32), s[3];
    T y = lin(g, modulate(g, x, mod, 0), w1);
    qkv(g, slice(g, y, 1, 0, 3 * E), L, qn, kn, s);
    T a = attend(g, s[0], s[1], s[2], L, cs, sn);
    net_end(&n, @[gated(g, x, lin(g, [g concatTensors:@[a, swiglu(g, slice(g, y, 1, 3 * E, 2 * FF))] dimension:1 name:nil], w2), mod, 2)]);
    return n;
}
// the streams' starts and what the time gives: modulations of the picture, the text, the single blocks and the last layer
static net head_net(int nt, int ni) {
    net n = net_new(); G g = n.g;
    T x = in(&n, SH(@(ni), @(CH)), F32), txt = in(&n, SH(@(nt), @(3 * TE)), F32), t = in(&n, SH(@1, @256), F32);
    T wx = in(&n, SH(@(E), @(CH)), F16), wt = in(&n, SH(@(E), @(3 * TE)), F16), a = in(&n, SH(@(E), @256), F16), b = in(&n, SH(@(E), @(E)), F16);
    #define LIN32(x, w) lin(g, x, cast(g, w, F32))
    T v = silu(g, LIN32(silu(g, LIN32(t, a)), b));
    NSMutableArray *o = [NSMutableArray arrayWithObject:[g concatTensors:@[LIN32(txt, wt), LIN32(x, wx)] dimension:0 name:nil]];
    static const int M[] = { 6, 6, 3, 2 };
    for (int i = 0; i < 4; i++) [o addObject:LIN32(v, in(&n, SH(@(M[i] * E), @(E)), F16))];
    net_end(&n, o);
    return n;
}
static net tail_net(int L, int nt, int no) {
    net n = net_new(); G g = n.g;
    T x = in(&n, SH(@(L), @(E)), F32), mod = in(&n, SH(@1, @(2 * E)), F32), w = in(&n, SH(@(CH), @(E)), F16);
    x = slice(g, x, 0, nt, no);
    net_end(&n, @[LIN32(add(g, mul(g, layer_norm(g, x), add(g, part(g, mod, 1), C(g, 1))), part(g, mod, 0)), w)]);
    return n;
}
// ---- FLUX 3: every block is a parallel one (attention and MLP side by side). The first 5 layers run apart on the picture,
// the pictures taken from and the text; the other 28 on all of them in that order, each with its own modulation.
// FLUX 3's residuals reach millions and half precision ends at 65504: these products are made at 1/256 of their size
static T lin_big(G g, T x, T w) { return mul(g, cast(g, lin(g, mul(g, cast(g, x, F32), C(g, 1.0 / 256)), w), F32), C(g, 256)); }
static net block_net(int n_, int per_token) {
    net n = net_new(); G g = n.g;
    T x = in(&n, SH(@(n_), @(E)), F32), cs = in(&n, ROPE_SHAPE(n_), F32), sn = in(&n, ROPE_SHAPE(n_), F32), mod = in(&n, SH(@(per_token ? n_ : 1), @(3 * E)), F32);
    T wq = in(&n, SH(@(E), @(E)), F16), wk = in(&n, SH(@(E), @(E)), F16), wv = in(&n, SH(@(E), @(E)), F16), mi = in(&n, SH(@(2 * FF), @(E)), F16);
    T ao = in(&n, SH(@(E), @(E)), F16), mo = in(&n, SH(@(E), @(FF)), F16), qn = in(&n, SH(@(HD)), F32), kn = in(&n, SH(@(HD)), F32), h[3] = { wq, wk, wv };
    T y = modulate(g, x, mod, 0);
    for (int i = 0; i < 3; i++) h[i] = [g transposeTensor:reshape(g, lin(g, y, h[i]), SH(@1, @(n_), @(HEADS), @(HD))) dimension:1 withDimension:2 name:nil];
    T a = attend(g, rms(g, h[0], qn, 1e-6), rms(g, h[1], kn, 1e-6), h[2], n_, cs, sn);
    T out = add(g, lin_big(g, a, ao), lin_big(g, swiglu(g, cast(g, lin(g, y, mi), F32)), mo));
    net_end(&n, @[gated(g, x, out, mod, 2)]);
    return n;
}
// the streams' starts, the modulations of the first layers (picture, taken from, text), of the others (a row a token) and of the last
static net head3_net(int no, int nc, int nt) {
    net n = net_new(); G g = n.g; int ni = no + nc;
    T x = in(&n, SH(@(ni), @(CH)), F32), txt = in(&n, SH(@(nt), @(8 * TE)), F32), now = in(&n, SH(@1, @256), F32), zero = in(&n, SH(@1, @256), F32), next = in(&n, SH(@1, @256), F32);
    T xo = in(&n, SH(@(E), @(CH)), F16), xc = in(&n, SH(@(E), @(CH)), F16), wt = in(&n, SH(@(E), @(8 * TE)), F16);
    T a = in(&n, SH(@(E), @256), F16), b = in(&n, SH(@(E), @(E)), F16), ra = in(&n, SH(@(E), @256), F16), rb = in(&n, SH(@(E), @(E)), F16);
    #define EMB(t, a, b) LIN32(silu(g, LIN32(t, a)), b)
    T to = EMB(next, ra, rb), v = silu(g, add(g, EMB(now, a, b), to)), v0 = silu(g, add(g, EMB(zero, a, b), to));   // only the picture being drawn has a time
    NSMutableArray *o = [NSMutableArray arrayWithObjects:LIN32(slice(g, x, 0, 0, no), xo), LIN32(txt, wt), nil], *all = [NSMutableArray array];
    for (int i = 0; i < 3; i++) [o addObject:LIN32(i ? v0 : v, in(&n, SH(@(3 * E), @(E)), F16))];
    const int len[3] = { no, nc, nt };
    for (int i = 0; i < 3; i++) {
        T w = in(&n, SH(@(3 * E), @(E)), F16);
        if (len[i]) [all addObject:[g broadcastTensor:LIN32(i ? v0 : v, w) toShape:SH(@(len[i]), @(3 * E)) name:nil]];
    }
    [o addObject:[g concatTensors:all dimension:0 name:nil]];
    [o addObject:LIN32(v, in(&n, SH(@(2 * E), @(E)), F16))];
    if (nc) [o addObject:LIN32(slice(g, x, 0, no, nc), xc)];
    net_end(&n, o);
    return n;
}
static int dit3_weights(flux2 *f) {
    NSMutableDictionary *d = [NSMutableDictionary new]; int bad = 0;
    #define W3(o, i, ...) do { char s[128]; snprintf(s, sizeof s, __VA_ARGS__); TD w = st_weight(f, &f->dit3, 1, s, o, i); if (w) d[@(s)] = w; else bad = 1; } while (0)
    W3(E, CH, "emb_in.image.weight"); W3(E, CH, "emb_in.image_cond.weight"); W3(E, 8 * TE, "txt_in.weight");
    W3(E, 256, "time_in.in_layer.weight"); W3(E, E, "time_in.out_layer.weight"); W3(E, 256, "ref_time_in.in_layer.weight"); W3(E, E, "ref_time_in.out_layer.weight");
    static const char *const M[] = { "image", "image_cond", "txt" };
    for (int i = 0; i < 3 && !bad; i++) { W3(3 * E, E, "early_stream_modulations.%s.lin.weight", M[i]); W3(3 * E, E, "single_stream_modulations.%s.lin.weight", M[i]); }
    W3(2 * E, E, "final_layer.image.adaLN_modulation.1.weight"); W3(CH, E, "final_layer.image.linear.weight");
    static const char *const B[] = { "content_mode_blocks.image", "content_mode_blocks.image_cond", "txt_mode_blocks", "single_blocks" };
    for (int k = 0; k < 4; k++) for (int l = 0; l < (k < 3 ? ND : NS3) && !bad; l++) {
        W3(E, E, "%s.%d.q_proj.weight", B[k], l); W3(E, E, "%s.%d.k_proj.weight", B[k], l); W3(E, E, "%s.%d.v_proj.weight", B[k], l);
        W3(2 * FF, E, "%s.%d.mlp_in.weight", B[k], l); W3(E, E, "%s.%d.attn_out.weight", B[k], l); W3(E, FF, "%s.%d.mlp_out.weight", B[k], l);
        W3(0, HD, "%s.%d.norm.query_norm.scale", B[k], l); W3(0, HD, "%s.%d.norm.key_norm.scale", B[k], l);
    }
    if (bad) { [d release]; return -1; }
    f->w = d;
    return 0;
}
static int dit_weights(flux2 *f) {
    if (f->w) return 0;
    if (f->v3) return dit3_weights(f);
    NSMutableDictionary *d = [NSMutableDictionary new]; int bad = 0;
    #define WT(o, i, ...) do { char s[96]; snprintf(s, sizeof s, __VA_ARGS__); TD w = weight(f, &f->dit, s, o, i); if (w) d[@(s)] = w; else bad = 1; } while (0)
    WT(E, CH, "img_in.weight"); WT(E, 3 * TE, "txt_in.weight"); WT(E, 256, "time_in.in_layer.weight"); WT(E, E, "time_in.out_layer.weight");
    WT(6 * E, E, "double_stream_modulation_img.lin.weight"); WT(6 * E, E, "double_stream_modulation_txt.lin.weight"); WT(3 * E, E, "single_stream_modulation.lin.weight");
    WT(2 * E, E, "final_layer.adaLN_modulation.1.weight"); WT(CH, E, "final_layer.linear.weight");
    for (int l = 0; l < ND && !bad; l++) for (int i = 0; i < 2; i++) {
        const char *k = i ? "img" : "txt";
        WT(3 * E, E, "double_blocks.%d.%s_attn.qkv.weight", l, k); WT(E, E, "double_blocks.%d.%s_attn.proj.weight", l, k);
        WT(0, HD, "double_blocks.%d.%s_attn.norm.query_norm.scale", l, k); WT(0, HD, "double_blocks.%d.%s_attn.norm.key_norm.scale", l, k);
        WT(2 * FF, E, "double_blocks.%d.%s_mlp.0.weight", l, k); WT(E, FF, "double_blocks.%d.%s_mlp.2.weight", l, k);
    }
    for (int l = 0; l < NS && !bad; l++) {
        WT(3 * E + 2 * FF, E, "single_blocks.%d.linear1.weight", l); WT(E, E + FF, "single_blocks.%d.linear2.weight", l);
        WT(0, HD, "single_blocks.%d.norm.query_norm.scale", l); WT(0, HD, "single_blocks.%d.norm.key_norm.scale", l);
    }
    if (bad) { [d release]; return -1; }
    f->w = d;
    return 0;
}
typedef struct { int nt, ni, no; TD cs, sn, rc[E3], rs[E3]; } seq;   // text, all picture tokens, those to draw (the first)
// positions (which picture, row, column, place in the text), 32 dimensions each. hw: rows and columns of each picture
static seq seq_new(flux2 *f, const int (*hw)[2], int n) {
    seq s = { .nt = f->v3 ? f->nt : FLUX2_TXT, .no = hw[0][0] * hw[0][1] };
    for (int i = 0; i < n; i++) s.ni += hw[i][0] * hw[i][1];
    int L = s.nt + s.ni, k = 0; float *c, *d;
    s.cs = data_new(f, ROPE_SHAPE(L), F32, (void **)&c); s.sn = data_new(f, ROPE_SHAPE(L), F32, (void **)&d);
    double theta = f->v3 ? 10000 : 2000, scale = f->v3 ? 0.5 : 1;
    #define PUT(t, y, x, l) do { double p[4] = { t, y, x, l }; for (int a = 0; a < 4; a++) for (int i = 0; i < 16; i++) { double r = p[a] * pow(theta, -i / 16.0); c[k] = cos(r); d[k++] = sin(r); } } while (0)
    #define TEXT for (int i = 0; i < s.nt; i++) PUT(0, 0, 0, i)
    if (!f->v3) TEXT;
    for (int i = 0; i < n; i++) for (int y = 0; y < hw[i][0]; y++) for (int x = 0; x < hw[i][1]; x++) {
        if (f->v3) PUT(0, y * scale, x * scale, -i);   // the picture 0, those taken from -1, -2...
        else PUT(10 * i, y, x, 0);
    }
    if (f->v3) TEXT;
    // another size: other graphs
    net_free(&f->dbl); net_free(&f->sgl); net_free(&f->head); net_free(&f->tail);
    for (int i = 0; i < E3; i++) net_free(&f->part[i]);
    if (f->v3) {
        const int len[E3] = { s.no, s.ni - s.no, s.nt };
        for (int i = 0, at = 0; i < E3; at += len[i++]) if (len[i]) {   // each part's own positions
            float *a, *b; s.rc[i] = data_new(f, ROPE_SHAPE(len[i]), F32, (void **)&a); s.rs[i] = data_new(f, ROPE_SHAPE(len[i]), F32, (void **)&b);
            memcpy(a, c + (size_t)at * HD / 2, (size_t)len[i] * HD / 2 * 4); memcpy(b, d + (size_t)at * HD / 2, (size_t)len[i] * HD / 2 * 4);
            f->part[i] = block_net(len[i], 0);
        }
        f->sgl = block_net(L, 1); f->head = head3_net(s.no, s.ni - s.no, s.nt); f->tail = tail_net(L, 0, s.no);
    } else {
        f->dbl = double_net(s.nt, s.ni); f->sgl = single_net(L); f->head = head_net(s.nt, s.ni); f->tail = tail_net(L, s.nt, s.no);
    }
    return s;
}
static TD time_embedding(flux2 *f, float t) {
    float *e; TD te = data_new(f, SH(@1, @256), F32, (void **)&e);
    for (int i = 0; i < 128; i++) { double a = 1000.0 * t * exp(-log(10000) * i / 128); e[i] = cos(a); e[128 + i] = sin(a); }
    return te;
}
static TD dit3(flux2 *f, const seq *s, TD x, TD txt, float t, float next) {
    #define W(...) f->w[[NSString stringWithFormat:__VA_ARGS__]]
    const int len[E3] = { s->no, s->ni - s->no, s->nt }, L = s->nt + s->ni;
    NSArray<TD> *h = net_run(f, &f->head, @[x, txt, time_embedding(f, t), time_embedding(f, 0), time_embedding(f, next),
        W(@"emb_in.image.weight"), W(@"emb_in.image_cond.weight"), W(@"txt_in.weight"), W(@"time_in.in_layer.weight"), W(@"time_in.out_layer.weight"),
        W(@"ref_time_in.in_layer.weight"), W(@"ref_time_in.out_layer.weight"),
        W(@"early_stream_modulations.image.lin.weight"), W(@"early_stream_modulations.image_cond.lin.weight"), W(@"early_stream_modulations.txt.lin.weight"),
        W(@"single_stream_modulations.image.lin.weight"), W(@"single_stream_modulations.image_cond.lin.weight"), W(@"single_stream_modulations.txt.lin.weight"),
        W(@"final_layer.image.adaLN_modulation.1.weight")]);
    TD part[E3] = { h[0], len[1] ? h[7] : nil, h[1] };
    static NSString *const B[] = { @"content_mode_blocks.image", @"content_mode_blocks.image_cond", @"txt_mode_blocks" };
    #define BLOCK(net_, y, cs, sn, mod, name, l) ({ NSMutableArray *a_ = [NSMutableArray arrayWithObjects:y, cs, sn, mod, nil]; \
        for (NSString *p_ in @[@"q_proj.weight", @"k_proj.weight", @"v_proj.weight", @"mlp_in.weight", @"attn_out.weight", @"mlp_out.weight", @"norm.query_norm.scale", @"norm.key_norm.scale"]) [a_ addObject:W(@"%@.%d.%@", name, l, p_)]; \
        net_run(f, net_, a_)[0]; })
    for (int i = 0; i < E3; i++) if (len[i]) {
        TD y = [part[i] retain];
        for (int l = 0; l < ND; l++) @autoreleasepool { TD z = [BLOCK(&f->part[i], y, s->rc[i], s->rs[i], h[2 + i], B[i], l) retain]; [y release]; y = z; }
        part[i] = [y autorelease];
    }
    float *p; TD J = data_new(f, SH(@(L), @(E)), F32, (void **)&p);
    for (int i = 0, at = 0; i < E3; at += len[i++]) if (len[i]) [part[i].mpsndarray readBytes:p + (size_t)at * E strideBytes:nil];
    TD y = [J retain];
    for (int l = 0; l < NS3; l++) @autoreleasepool { TD z = [BLOCK(&f->sgl, y, s->cs, s->sn, h[5], @"single_blocks", l) retain]; [y release]; y = z; }
    return net_run(f, &f->tail, @[[y autorelease], h[6], W(@"final_layer.image.linear.weight")])[0];
}
static TD dit(flux2 *f, const seq *s, TD x, TD txt, float t, float next) {   // the velocity of the s->no first tokens, from t to next
    if (f->v3) return dit3(f, s, x, txt, t, next);
    TD te = time_embedding(f, t);
    NSArray<TD> *h = net_run(f, &f->head, @[x, txt, te, W(@"img_in.weight"), W(@"txt_in.weight"), W(@"time_in.in_layer.weight"), W(@"time_in.out_layer.weight"),
        W(@"double_stream_modulation_img.lin.weight"), W(@"double_stream_modulation_txt.lin.weight"), W(@"single_stream_modulation.lin.weight"), W(@"final_layer.adaLN_modulation.1.weight")]);
    TD y = [h[0] retain];
    for (int l = 0; l < ND + NS; l++) @autoreleasepool {
        NSMutableArray *a = [NSMutableArray arrayWithObjects:y, s->cs, s->sn, nil];
        if (l < ND) {
            [a addObjectsFromArray:@[h[2], h[1]]];
            for (NSString *k in @[@"txt", @"img"]) for (NSString *p in @[@"attn.qkv.weight", @"attn.proj.weight", @"attn.norm.query_norm.scale", @"attn.norm.key_norm.scale", @"mlp.0.weight", @"mlp.2.weight"]) [a addObject:W(@"double_blocks.%d.%@_%@", l, k, p)];
        } else {
            [a addObject:h[3]];
            for (NSString *p in @[@"linear1.weight", @"linear2.weight", @"norm.query_norm.scale", @"norm.key_norm.scale"]) [a addObject:W(@"single_blocks.%d.%@", l - ND, p)];
        }
        TD z = [net_run(f, l < ND ? &f->dbl : &f->sgl, a)[0] retain];
        [y release]; y = z;
    }
    return net_run(f, &f->tail, @[[y autorelease], h[4], W(@"final_layer.linear.weight")])[0];
}

// ---------- autoencoder, one graph for a size; rows are [1, channels, height, width] ----------
typedef struct { flux2 *f; G g; int bad; } vg;
static T vw(vg *v, NSString *name, NSArray<NSNumber *> *as) {   // a constant; as: another shape
    NSArray *s; size_t n; const float *x = vae_tensor(v->f, name, &s, &n);
    if (!x) { v->bad = 1; return [v->g constantWithScalar:0 shape:as ?: SH(@1, @1, @1, @1) dataType:F32]; }
    return [v->g constantWithData:[NSData dataWithBytesNoCopy:(void *)x length:n * 4 freeWhenDone:YES] shape:as ?: s dataType:F32];
}
static T conv(vg *v, T x, NSString *p, int pad, int stride) {   // stride 2: padded on the right and below only
    T w = vw(v, [p stringByAppendingString:@".weight"], nil);
    if (v->bad) return x;
    MPSGraphConvolution2DOpDescriptor *d = [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:stride strideInY:stride dilationRateInX:1 dilationRateInY:1 groups:1
        paddingLeft:stride > 1 ? 0 : pad paddingRight:pad paddingTop:stride > 1 ? 0 : pad paddingBottom:pad paddingStyle:MPSGraphPaddingStyleExplicit dataLayout:MPSGraphTensorNamedDataLayoutNCHW weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    T b = vw(v, [p stringByAppendingString:@".bias"], SH(@1, w.shape[0], @1, @1));
    return add(v->g, [v->g convolution2DWithSourceTensor:x weightsTensor:w descriptor:d name:nil], b);
}
static T group_norm(vg *v, T x, NSString *p) {
    G g = v->g; NSArray *s = x.shape; NSNumber *c = s[1];
    T y = reshape(g, x, SH(@32, @(c.intValue / 32 * [s[2] intValue] * [s[3] intValue])));
    T d = sub(g, y, [g meanOfTensor:y axes:@[@1] name:nil]);
    y = reshape(g, mul(g, d, [g reciprocalSquareRootWithTensor:add(g, [g meanOfTensor:mul(g, d, d) axes:@[@1] name:nil], C(g, 1e-6)) name:nil]), s);
    return add(g, mul(g, y, vw(v, [p stringByAppendingString:@".weight"], SH(@1, c, @1, @1))), vw(v, [p stringByAppendingString:@".bias"], SH(@1, c, @1, @1)));
}
static T resnet(vg *v, T x, NSString *p, int shortcut) {
    #define P(s) [p stringByAppendingString:@s]
    T h = conv(v, silu(v->g, group_norm(v, x, P(".norm1"))), P(".conv1"), 1, 1);
    h = conv(v, silu(v->g, group_norm(v, h, P(".norm2"))), P(".conv2"), 1, 1);
    return add(v->g, shortcut ? conv(v, x, P(".conv_shortcut"), 0, 1) : x, h);
}
static T middle(vg *v, T x, NSString *p) {
    G g = v->g;
    x = resnet(v, x, P(".resnets.0"), 0);
    NSArray *s = x.shape; NSNumber *c = s[1], *n = @([s[2] intValue] * [s[3] intValue]);
    T h = [g transposeTensor:reshape(g, group_norm(v, x, P(".attentions.0.group_norm")), SH(@1, @1, c, n)) dimension:2 withDimension:3 name:nil];
    T (^l)(T, NSString *) = ^(T t, NSString *q) {
        T w = vw(v, [NSString stringWithFormat:@"%@.attentions.0.%@.weight", p, q], nil), b = vw(v, [NSString stringWithFormat:@"%@.attentions.0.%@.bias", p, q], nil);
        return v->bad ? t : add(g, lin(g, t, w), b);
    };
    h = l([g scaledDotProductAttentionWithQueryTensor:l(h, @"to_q") keyTensor:l(h, @"to_k") valueTensor:l(h, @"to_v") scale:1 / sqrtf(c.intValue) name:nil], @"to_out.0");
    x = add(g, x, reshape(g, [g transposeTensor:h dimension:2 withDimension:3 name:nil], s));
    return resnet(v, x, P(".resnets.1"), 0);
}
static TD vae_run(flux2 *f, TD z, int decode) {
    net n = net_new(); vg v = { f, n.g }; G g = n.g;
    T x = in(&n, z.shape, F32);
    #define NAME(...) [NSString stringWithFormat:__VA_ARGS__]
    if (decode) {
        x = conv(&v, conv(&v, x, @"post_quant_conv", 0, 1), @"decoder.conv_in", 1, 1);
        x = middle(&v, x, @"decoder.mid_block");
        for (int l = 0; l < 4; l++) {
            for (int i = 0; i < 3; i++) x = resnet(&v, x, NAME(@"decoder.up_blocks.%d.resnets.%d", l, i), l > 1 && !i);
            if (l == 3) break;
            x = [g resizeTensor:x size:SH(@([x.shape[2] intValue] * 2), @([x.shape[3] intValue] * 2)) mode:MPSGraphResizeNearest centerResult:YES alignCorners:NO layout:MPSGraphTensorNamedDataLayoutNCHW name:nil];
            x = conv(&v, x, NAME(@"decoder.up_blocks.%d.upsamplers.0.conv", l), 1, 1);
        }
        x = conv(&v, silu(g, group_norm(&v, x, @"decoder.conv_norm_out")), @"decoder.conv_out", 1, 1);
    } else {
        x = conv(&v, x, @"encoder.conv_in", 1, 1);
        for (int l = 0; l < 4; l++) {
            for (int i = 0; i < 2; i++) x = resnet(&v, x, NAME(@"encoder.down_blocks.%d.resnets.%d", l, i), (l == 1 || l == 2) && !i);
            if (l < 3) x = conv(&v, x, NAME(@"encoder.down_blocks.%d.downsamplers.0.conv", l), 1, 2);
        }
        x = middle(&v, x, @"encoder.mid_block");
        x = conv(&v, conv(&v, silu(g, group_norm(&v, x, @"encoder.conv_norm_out")), @"encoder.conv_out", 1, 1), @"quant_conv", 0, 1);
        if (!v.bad) x = slice(g, x, 1, 0, Z);   // the mean; the rest is the variance
    }
    TD r = nil;
    if (!v.bad) { net_end(&n, @[x]); r = net_run(f, &n, @[z])[0]; }
    net_free(&n);
    return r;
}
// latents [32, 2h, 2w] <-> tokens [h * w, 128], with the autoencoder's own mean and variance; to: into tokens
static int patches(flux2 *f, float *z, float *t, int h, int w, int to) {
    NSArray *s; size_t n[2]; const float *m = vae_tensor(f, @"bn.running_mean", &s, &n[0]), *v = vae_tensor(f, @"bn.running_var", &s, &n[1]);
    int ok = m && v && n[0] == CH && n[1] == CH;
    for (int y = 0; ok && y < h; y++) for (int x = 0; x < w; x++) for (int c = 0; c < CH; c++) {
        float *a = t + ((size_t)y * w + x) * CH + c, *b = z + ((size_t)(c / 4) * 2 * h + 2 * y + c / 2 % 2) * 2 * w + 2 * x + c % 2, sd = sqrtf(v[c] + 1e-4f);
        if (to) *a = (*b - m[c]) / sd; else *b = *a * sd + m[c];
    }
    free((void *)m); free((void *)v);
    return ok ? 0 : -1;
}

// ---------- the picture ----------
void flux2_schedule(int steps, int tokens, float *t) {   // the more tokens, the longer it stays near the noise
    double hi = 0.00016927 * tokens + 0.45666666, lo = 8.73809524e-05 * tokens + 1.89833333, a = (hi - lo) / 190, mu = tokens > 4300 ? hi : a * steps + hi - 200 * a;
    for (int i = 0; i <= steps; i++) { double u = 1 - (double)i / steps; t[i] = i == steps ? 0 : exp(mu) / (exp(mu) + 1 / u - 1); }
}
static uint64_t rnd64(uint64_t *s) { uint64_t z = *s += 0x9e3779b97f4a7c15; z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9; z = (z ^ z >> 27) * 0x94d049bb133111eb; return z ^ z >> 31; }
static void gauss(float *x, size_t n, uint64_t seed) {
    for (size_t i = 0; i < n; i += 2) {
        double u = ((rnd64(&seed) >> 11) + 1) * 0x1p-53, v = (rnd64(&seed) >> 11) * 0x1p-53, r = sqrt(-2 * log(u));
        x[i] = r * cos(2 * M_PI * v); if (i + 1 < n) x[i + 1] = r * sin(2 * M_PI * v);
    }
}
static void read_back(TD d, float *x) { [d.mpsndarray readBytes:x strideBytes:nil]; }
static int encode_pic(flux2 *f, const flux2_pic *p, float *tok) {
    float *x; TD X = data_new(f, SH(@1, @3, @(p->h), @(p->w)), F32, (void **)&x);
    size_t n = (size_t)p->w * p->h;
    for (size_t i = 0; i < n; i++) for (int c = 0; c < 3; c++) x[c * n + i] = p->rgb[i * 3 + c] / 127.5f - 1;
    TD z = vae_run(f, X, 0); if (!z) return -1;
    float *t = malloc(n / 64 * Z * 4); if (!t) abort();
    read_back(z, t);
    int r = patches(f, t, tok, p->h / 16, p->w / 16, 1);
    free(t); return r;
}
uint8_t *flux2_run(flux2 *f, const flux2_job *j, char *err, int nerr) {
    #define FAIL(...) do { snprintf(err, nerr, __VA_ARGS__); goto fail; } while (0)
    #define AT(s, i, n) do { if (j->progress && j->progress(j->user, s, i, n)) FAIL("stopped"); } while (0)
    float *kept = NULL, *noise = NULL, *z = NULL, *m = NULL; uint8_t *rgb = NULL; int ok = 0;
    @autoreleasepool {
        int h = j->h / 16, w = j->w / 16, no = h * w, n = no, hw[FLUX2_REFS + 1][2] = { { h, w } };
        if (j->w % 16 || j->h % 16 || h < 4 || w < 4 || no > 8192 || j->steps < 0 || j->steps > FLUX2_STEPS || j->n_ref < 0 || j->n_ref > FLUX2_REFS) FAIL("the size must be a multiple of 16, from 64 to 2 megapixels");
        for (int i = 0; i < j->n_ref; i++) {
            const flux2_pic *p = &j->ref[i];
            if (p->w % 16 || p->h % 16 || p->w < 64 || p->h < 64 || (long)p->w * p->h > 8192L * 256) FAIL("a picture's sides must be multiples of 16, up to 2 megapixels");
            hw[i + 1][0] = p->h / 16; hw[i + 1][1] = p->w / 16; n += hw[i + 1][0] * hw[i + 1][1];
        }
        if (j->mask && (!j->n_ref || j->ref[0].w != j->w || j->ref[0].h != j->h)) FAIL("a mask needs a picture of the same size");
        if (!f->prompt || strcmp(f->prompt, j->prompt)) {
            AT("text", 0, 1);
            free(f->prompt); f->prompt = NULL; [f->txt release];
            f->txt = [text_encode(f, j->prompt) retain];
            if (!f->txt) FAIL("the text could not be read: is the text encoder's file complete?");
            f->prompt = strdup(j->prompt);
        }
        float *x; TD X = data_new(f, SH(@(n), @(CH)), F32, (void **)&x);
        if (!X) FAIL("not enough memory for this size");
        noise = malloc((size_t)no * CH * 4); if (!noise) abort();
        gauss(noise, (size_t)no * CH, j->seed);
        memcpy(x, noise, (size_t)no * CH * 4);
        for (int i = 0, at = no; i < j->n_ref; at += hw[i + 1][0] * hw[i + 1][1], i++) {
            AT("read", i, j->n_ref);
            if (encode_pic(f, &j->ref[i], x + (size_t)at * CH)) FAIL("the picture could not be read: is the autoencoder's file complete?");
        }
        if (j->mask) {   // what each token may change: all of it, if any of its pixels may
            m = calloc(no, sizeof *m); kept = malloc((size_t)no * CH * 4); if (!m || !kept) abort();
            memcpy(kept, x + (size_t)no * CH, (size_t)no * CH * 4);
            for (int y = 0; y < j->h; y++) for (int c = 0; c < j->w; c++) if (j->mask[(size_t)y * j->w + c]) m[y / 16 * w + c / 16] = 1;
        }
        if (!f->w) { AT("load", 0, 1); if (dit_weights(f)) FAIL("the picture model could not be loaded: is its file complete?"); }
        seq s = seq_new(f, hw, j->n_ref + 1);
        int steps = j->steps ? j->steps : f->v3 ? 16 : 4;
        float t[FLUX2_STEPS + 1]; flux2_schedule(steps, no, t);
        if (f->v3) for (int i = 0; i <= steps; i++) { double u = 1 - (double)i / steps; t[i] = 16 * u / (1 + 15 * u); }   // FLUX 3's, the same for all sizes
        float *v = malloc((size_t)no * CH * 4); if (!v) abort();
        for (int i = 0; i < steps; i++) @autoreleasepool {
            if (j->progress && j->progress(j->user, "step", i, steps)) { free(v); FAIL("stopped"); }
            read_back(dit(f, &s, X, f->txt, t[i], t[i + 1]), v);
            for (size_t k = 0; k < (size_t)no * CH; k++) {
                x[k] += (t[i + 1] - t[i]) * v[k];
                if (m && !m[k / CH]) x[k] = (1 - t[i + 1]) * kept[k] + t[i + 1] * noise[k];   // the kept part, as noisy as the rest
            }
        }
        free(v);
        AT("draw", 0, 1);
        float *zp; TD Zd = data_new(f, SH(@1, @(Z), @(2 * h), @(2 * w)), F32, (void **)&zp);
        if (patches(f, zp, x, h, w, 0)) FAIL("the autoencoder's file is not complete");
        TD o = vae_run(f, Zd, 1); if (!o) FAIL("the autoencoder's file is not complete");
        size_t px = (size_t)j->w * j->h;
        z = malloc(px * 3 * 4); rgb = malloc(px * 3); if (!z || !rgb) abort();
        read_back(o, z);
        for (size_t i = 0; i < px; i++) for (int c = 0; c < 3; c++) {
            float q = (z[c * px + i] + 1) * 127.5f;
            if (!isfinite(q)) FAIL("the calculation failed (not a number)");
            rgb[i * 3 + c] = q < 0 ? 0 : q > 255 ? 255 : (uint8_t)lrintf(q);
        }
        ok = 1;
        fail:;
    }
    free(kept); free(noise); free(z); free(m);
    if (!ok) { free(rgb); rgb = NULL; }
    return rgb;
}
flux2 *flux2_load(const char *dit, const char *enc, const char *vae) {
    flux2 *f = calloc(1, sizeof *f); if (!f) abort();
    f->dev = MTLCreateSystemDefaultDevice(); f->q = [f->dev newCommandQueue];
    if (!f->q) { fprintf(stderr, "flux2: no Metal device\n"); return NULL; }
    const char *dot = strrchr(dit, '.');
    f->v3 = dot && !strcmp(dot, ".safetensors");
    if (gguf_open(&f->enc, enc)) return NULL;
    if (f->v3) {
        const char *slash = strrchr(dit, '/'); int dir = slash ? (int)(slash - dit) + 1 : 0;
        for (int i = 0; i < 2; i++) {
            char p[4096]; snprintf(p, sizeof p, "%.*stext_encoder/model-%05d-of-00002.safetensors", dir, dit, i + 1);
            if (st_open(&f->enc3[i], p)) return NULL;
        }
        if (st_open(&f->dit3, dit)) return NULL;
    } else if (gguf_open(&f->dit, dit)) return NULL;
    if (!(f->tok = tok_load(&f->enc)) || st_open(&f->vae, vae)) return NULL;
    return f;
}

// ---------- for the tests ----------
int flux2_debug_text(flux2 *f, const char *p, float *out) { @autoreleasepool { TD t = text_encode(f, p); if (!t) return -1; read_back(t, out); return 0; } }
int flux2_debug_dit(flux2 *f, const float *x, int h, int w, const float *txt, float t, float *out) {
    @autoreleasepool {
        if (dit_weights(f)) return -1;
        int hw[1][2] = { { h, w } }; f->nt = FLUX2_TXT; seq s = seq_new(f, hw, 1); float *a, *b;
        TD X = data_new(f, SH(@(h * w), @(CH)), F32, (void **)&a), Y = data_new(f, SH(@(FLUX2_TXT), @(3 * TE)), F32, (void **)&b);
        memcpy(a, x, (size_t)h * w * CH * 4); memcpy(b, txt, (size_t)FLUX2_TXT * 3 * TE * 4);
        read_back(dit(f, &s, X, Y, t, 0), out); return 0;
    }
}
int flux2_debug_vae(flux2 *f, const float *z, int h, int w, float *rgb) {
    @autoreleasepool { float *a; TD X = data_new(f, SH(@1, @(Z), @(h), @(w)), F32, (void **)&a); memcpy(a, z, (size_t)Z * h * w * 4); TD o = vae_run(f, X, 1); if (!o) return -1; read_back(o, rgb); return 0; }
}
int flux2_debug_encode(flux2 *f, const float *rgb, int h, int w, float *z) {
    @autoreleasepool {
        float *a; TD X = data_new(f, SH(@1, @3, @(h), @(w)), F32, (void **)&a); memcpy(a, rgb, (size_t)3 * h * w * 4);
        TD o = vae_run(f, X, 0); if (!o) return -1;
        float *t = malloc((size_t)Z * h * w / 64 * 4); if (!t) abort();
        read_back(o, t); int r = patches(f, t, z, h / 16, w / 16, 1); free(t); return r;
    }
}
