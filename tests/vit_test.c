// Image input of Mistral 5, Inkling 2 and Muse Glimmer against llama.cpp mtmd: the size and the embeddings of every image
// (vit_encode vs mtmd_encode_chunk on the same decoded pixels), then the logits after a prompt holding the first one,
// evaluated whole and again in two parts cut inside the image, as when a request stops there. llama.cpp runs first and is
// freed: its encoder on the GPU, the language model on the CPU, read in place (Mistral's does not fit in the memory).
// Cells of low norm are ill-conditioned: llama.cpp's own CPU and Metal encoders agree less than ours and its Metal one.
// usage: vit_test model.gguf mmproj.gguf image...     REF_CPU=1: its encoder on the CPU too   EMBD=1: no prompt
#include "glimmer.h"
#include "inkling2.h"
#include "mistral5.h"
#include "vision.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAXI = 32, CTX = 8192 };
static const struct { const char *prompt, *cell; } KIND[] = {
    [VIT_MISTRAL5] = { "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]<__media__>What is in this image?[/INST]", "[IMG]" },
    [VIT_INKLING2] = { "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><__media__><|end_message|>"
                       "<|message_user|><|content_text|>What is in this image?<|end_message|><|message_model|>", "<|unused_200054|>" },
    [VIT_GLIMMER] = { "<|begin_of_text|><|start|>user<|message|><__media__>What is in this image?<|eot|><|start|>assistant to=user<|message|>", "<|patch|>" },
};
static mi5 *MI; static glim *GL; static ink2 *I2;
static const float *eval(const int32_t *t, int n) { return MI ? mi5_eval_gpu(MI, t, n) : GL ? glim_eval_gpu(GL, t, n) : ink2_eval_gpu(I2, t, n); }
static void reset(void) { if (MI) mi5_reset(MI); else if (GL) glim_reset(GL); else ink2_reset(I2); }

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static double corr(const float *a, const float *b, size_t n) {
    double ma = 0, mb = 0, sa = 0, sb = 0, sab = 0;
    for (size_t i = 0; i < n; i++) ma += a[i], mb += b[i];
    ma /= n; mb /= n;
    for (size_t i = 0; i < n; i++) { double x = a[i] - ma, y = b[i] - mb; sa += x * x; sb += y * y; sab += x * y; }
    return sab / sqrt(sa * sb);
}
static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }
static uint8_t *load(const char *path, int *w, int *h) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
    uint8_t *d = malloc(n), *rgb = fread(d, 1, n, f) == (size_t)n ? vision_decode(d, n, w, h) : NULL;
    fclose(f); free(d);
    return rgb;
}

int main(int argc, char **argv) {
    int ni = argc - 3, w[MAXI], h[MAXI], n = 0, bad = 0;
    if (ni < 1 || ni > MAXI) { fprintf(stderr, "usage: vit_test model.gguf mmproj.gguf image...\n"); return 2; }
    uint8_t *rgb[MAXI]; float *ref[MAXI]; size_t rn[MAXI]; double rt[MAXI]; int32_t toks[CTX];
    for (int i = 0; i < ni; i++) if (!(rgb[i] = load(argv[3 + i], &w[i], &h[i]))) { fprintf(stderr, "cannot decode %s\n", argv[3 + i]); return 2; }
    int type = mi5_is_model(argv[1]) ? VIT_MISTRAL5 : glim_is_model(argv[1]) ? VIT_GLIMMER : VIT_INKLING2, brk = type == VIT_MISTRAL5;   // brk: a break after each row
    const char *lim = getenv("METALMOE_IMG_MAX_TOKENS");

    llama_backend_init();
    struct llama_model_params lp = llama_model_default_params(); lp.n_gpu_layers = 0; lp.use_extra_bufts = false;
    struct llama_model *lm = llama_model_load_from_file(argv[1], lp);
    struct mtmd_context_params mp = mtmd_context_params_default(); mp.use_gpu = !getenv("REF_CPU"); mp.warmup = false;
    if (!brk) mp.image_max_tokens = lim && atoi(lim) > 0 ? atoi(lim) : VIT_MAX_CELLS;
    mtmd_context *mc = lm ? mtmd_init_from_file(argv[2], lm, mp) : NULL;
    struct llama_context_params cp = llama_context_default_params(); cp.n_ctx = CTX; cp.offload_kqv = false; cp.op_offload = false;
    struct llama_context *lc = mc ? llama_init_from_model(lm, cp) : NULL;
    if (!lc) { fprintf(stderr, "llama.cpp setup failed\n"); return 1; }
    int E = llama_model_n_embd_inp(lm), nv = llama_vocab_n_tokens(llama_model_get_vocab(lm)), text = !getenv("EMBD");
    float *lref = malloc(nv * sizeof *lref);
    for (int i = 0; i < ni; i++) {
        mtmd_bitmap *bm = mtmd_bitmap_init(w[i], h[i], rgb[i]);
        mtmd_input_chunks *ch = mtmd_input_chunks_init();
        struct mtmd_input_text it = { KIND[type].prompt, strlen(KIND[type].prompt), brk, true };
        if (mtmd_tokenize(mc, ch, &it, (const mtmd_bitmap **)&bm, 1)) { fprintf(stderr, "mtmd_tokenize failed\n"); return 1; }
        for (size_t k = 0; k < mtmd_input_chunks_size(ch); k++) {
            const mtmd_input_chunk *c = mtmd_input_chunks_get(ch, k);
            size_t nt = mtmd_input_chunk_get_n_tokens(c);
            if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                const llama_token *t = mtmd_input_chunk_get_tokens_text(c, &nt);
                if (!i) memcpy(toks + n, t, nt * sizeof *t), n += (int)nt;
                continue;
            }
            double t0 = now();
            if (mtmd_encode_chunk(mc, c)) { fprintf(stderr, "mtmd_encode_chunk failed\n"); return 1; }
            rt[i] = now() - t0; rn[i] = nt;
            ref[i] = malloc(nt * E * sizeof(float)); memcpy(ref[i], mtmd_get_output_embd(mc), nt * E * sizeof(float));
            if (!i) for (size_t j = 0; j < nt; j++) toks[n++] = -1;   // cells and breaks: ours are filled in below
        }
        llama_pos np;
        if (!i && text && mtmd_helper_eval_chunks(mc, lc, ch, 0, 0, 512, true, &np)) { fprintf(stderr, "eval failed\n"); return 1; }
        if (!i && text) memcpy(lref, llama_get_logits_ith(lc, -1), nv * sizeof *lref);
        mtmd_input_chunks_free(ch); mtmd_bitmap_free(bm);
    }
    mtmd_free(mc); llama_free(lc); llama_model_free(lm); llama_backend_free();

    if (type == VIT_MISTRAL5) MI = mi5_load(argv[1], NULL, argv[2], CTX);
    else if (type == VIT_GLIMMER) GL = glim_load(argv[1], argv[2], CTX);
    else if (!(I2 = ink2_load(argv[1], CTX)) || ink2_gpu_init(I2, argv[2])) return 1;
    vit *v = MI ? mi5_vit(MI) : GL ? glim_vit(GL) : I2 ? ink2_vit(I2) : NULL;
    if (!v) return 1;
    const tokenizer *tok = MI ? mi5_tok(MI) : GL ? glim_tok(GL) : ink2_tok(I2);
    if (MI || GL || ink2_n_vocab(I2) < nv) nv = MI ? mi5_n_vocab(MI) : GL ? glim_n_vocab(GL) : ink2_n_vocab(I2);
    float *first = NULL; int cells = 0;
    for (int i = 0; i < ni; i++) {
        int nx, ny; double t0 = now(), all = 0, worst = 1;
        float *e = vit_encode(v, rgb[i], w[i], h[i], &nx, &ny);
        t0 = now() - t0;
        if (!e || (size_t)(nx * ny + brk * (ny - 1)) != rn[i]) { printf("%s %dx%d: ours %d x %d cells, llama.cpp %zu tokens: DIFFERENT\n", argv[3 + i], w[i], h[i], nx, ny, rn[i]); return 1; }
        for (int y = 0; y < ny; y++) for (int x = 0; x < nx; x++) {
            double c = corr(e + (size_t)(y * nx + x) * E, ref[i] + (size_t)(y * (nx + brk) + x) * E, E);
            all += c; if (c < worst) worst = c;
        }
        all /= nx * ny; bad |= !(all > 0.99);
        printf("image %dx%d -> %dx%d cells in %.2f s (llama.cpp %.2f) | embeddings corr mean %.6f, worst cell %.6f\n", w[i], h[i], nx, ny, t0, rt[i], all, worst);
        if (i) { free(e); continue; }
        first = e; cells = nx * ny;
        for (int p = 0, k = 0; p < n; p++) if (toks[p] < 0) k++, toks[p] = tok_find(tok, brk && k % (nx + 1) == 0 ? "[IMG_BREAK]" : KIND[type].cell);
    }
    if (!text) { printf(bad ? "FAILED\n" : "OK\n"); return bad; }
    float *a = malloc(nv * sizeof *a), *copy = malloc((size_t)cells * E * sizeof *copy); const float *b;
    memcpy(copy, first, (size_t)cells * E * sizeof *copy);
    if (vit_add(v, first, 0, cells) || !(b = eval(toks, n))) return 1;
    memcpy(a, b, nv * sizeof *a);
    printf("prompt with the first image, %d tokens | logits corr %.6f | top ours %d llama.cpp %d\n", n, corr(a, lref, nv), argmax(a, nv), argmax(lref, nv));
    bad |= argmax(a, nv) != argmax(lref, nv);
    int cut = 0, k = 0, pad = tok_find(tok, KIND[type].cell);
    while (k < (cells + 1) / 2) k += toks[cut++] == pad;
    float *half = malloc((size_t)cells * E * sizeof *half);
    memcpy(half, copy, (size_t)cells * E * sizeof *half);
    reset();
    if (vit_add(v, copy, 0, cells) || !eval(toks, cut)) return 1;
    vit_clear(v);   // the request stopped here; the next one goes on from the cached cells
    if (vit_add(v, half, k, cells) || !(b = eval(toks + cut, n - cut))) return 1;
    double c = corr(a, b, nv);
    printf("the same in two parts cut after %d of %d cells | corr %.6f | top %d\n", k, cells, c, argmax(b, nv));
    bad |= argmax(b, nv) != argmax(a, nv) || !(c > 0.995);   // Mistral's logits depend on how a prompt is cut into blocks, text too
    printf(bad ? "FAILED\n" : "OK\n");
    return bad;
}
