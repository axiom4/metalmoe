// Image input against llama.cpp mtmd: the image embeddings (vision_encode vs mtmd_encode_chunk on the same decoded
// pixels) and the language model's logits after a prompt holding the image (M-RoPE positions, image rows in place of
// token embeddings). llama.cpp runs first and is freed: both models at once exhaust 36 GB. Then an image left queued by
// an interrupted request, cleared with metalmoe_clear_images: the run after it must give the same logits.
// usage: vision_test model-00001.gguf mmproj.gguf image ["prompt with <__media__>"]
#include "metalmoe.h"
#include "vision.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static double corr(const float *a, const float *b, size_t n, double *dmax) {
    double ma = 0, mb = 0, sa = 0, sb = 0, sab = 0; *dmax = 0;
    for (size_t i = 0; i < n; i++) ma += a[i], mb += b[i];
    ma /= n; mb /= n;
    for (size_t i = 0; i < n; i++) {
        double d = fabs(a[i] - b[i]); if (d > *dmax) *dmax = d;
        sa += (a[i] - ma) * (a[i] - ma); sb += (b[i] - mb) * (b[i] - mb); sab += (a[i] - ma) * (b[i] - mb);
    }
    return sab / sqrt(sa * sb);
}
static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: vision_test model mmproj image [prompt]\n"); return 2; }
    const char *prompt = argc > 4 ? argv[4] :
        "<|im_start|>user\n<__media__>Describe this image in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    FILE *f = fopen(argv[3], "rb");
    if (!f) return 2;
    fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *file = malloc(len);
    if (fread(file, 1, len, f) != (size_t)len) return 2;
    fclose(f);
    int w, h;
    uint8_t *rgb = vision_decode(file, len, &w, &h);
    if (!rgb) { fprintf(stderr, "cannot decode %s\n", argv[3]); return 2; }

    // phase 1: llama.cpp, on the same pixels
    llama_backend_init();
    struct llama_model *lm = llama_model_load_from_file(argv[1], llama_model_default_params());
    struct mtmd_context_params mp = mtmd_context_params_default();
    mp.image_min_tokens = 8; mp.image_max_tokens = 1024;   // vision_size's defaults
    if (getenv("REF_CPU")) mp.use_gpu = false;             // encoder reference on the CPU: f32 throughout
    mtmd_context *mc = lm ? mtmd_init_from_file(argv[2], lm, mp) : NULL;
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 2048; cp.n_ubatch = 2048;
    struct llama_context *lc = mc ? llama_init_from_model(lm, cp) : NULL;
    if (!lc) { fprintf(stderr, "llama.cpp setup failed\n"); return 1; }
    mtmd_bitmap *bm = mtmd_bitmap_init(w, h, rgb);
    mtmd_input_chunks *ch = mtmd_input_chunks_init();
    struct mtmd_input_text it = { prompt, strlen(prompt), false, true };
    int nbm = strstr(prompt, mtmd_default_marker()) != NULL;   // a prompt without the marker: text-only baseline
    if (mtmd_tokenize(mc, ch, &it, (const mtmd_bitmap **)&bm, nbm)) { fprintf(stderr, "mtmd_tokenize failed\n"); return 1; }
    int E = llama_model_n_embd_inp(lm), nv = llama_vocab_n_tokens(llama_model_get_vocab(lm)), n = 0, n_img = 0;
    int32_t *toks = malloc(8192 * sizeof *toks);
    float *ref_e = NULL;
    for (size_t i = 0; i < mtmd_input_chunks_size(ch); i++) {
        const mtmd_input_chunk *c = mtmd_input_chunks_get(ch, i);
        size_t nt = mtmd_input_chunk_get_n_tokens(c);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            const llama_token *t = mtmd_input_chunk_get_tokens_text(c, &nt);
            memcpy(toks + n, t, nt * sizeof *t);
        } else {
            if (mtmd_encode_chunk(mc, c)) { fprintf(stderr, "mtmd_encode_chunk failed\n"); return 1; }
            ref_e = malloc(nt * E * sizeof(float));
            memcpy(ref_e, mtmd_get_output_embd(mc), nt * E * sizeof(float));
            for (size_t j = 0; j < nt; j++) toks[n + j] = 248056;   // <|image_pad|>
            n_img = (int)nt;
        }
        n += (int)nt;
    }
    llama_pos np;
    if (mtmd_helper_eval_chunks(mc, lc, ch, 0, 0, 2048, true, &np)) { fprintf(stderr, "eval failed\n"); return 1; }
    float *ref = malloc(nv * sizeof(float));
    memcpy(ref, llama_get_logits_ith(lc, -1), nv * sizeof(float));
    mtmd_input_chunks_free(ch); mtmd_bitmap_free(bm); mtmd_free(mc);
    llama_free(lc); llama_model_free(lm); llama_backend_free();

    // phase 2: ours
    vision *v = vision_load(argv[2]);
    if (!v) return 1;
    int nx, ny;
    double t0 = now();
    float *emb = vision_encode(v, rgb, w, h, &nx, &ny);
    double te = now() - t0;
    if (!n_img) {   // baseline: the same comparison on text alone
        metalmoe *m = metalmoe_load(argv[1], 4096);
        if (!m || metalmoe_gpu_init(m)) return 1;
        float *a = metalmoe_eval_gpu(m, toks, n);
        double dm, c = corr(a, ref, nv, &dm);
        printf("text only: %d tokens | logits corr %.6f maxdiff %.3f | top ours %d llama %d\n", n, c, dm, argmax(a, nv), argmax(ref, nv));
        return 0;
    }
    if (!emb || nx * ny != n_img) { fprintf(stderr, "ours: %d x %d tokens, llama.cpp %d\n", nx, ny, n_img); return 1; }
    double dmax, ce = corr(emb, ref_e, (size_t)n_img * E, &dmax), worst = 1;
    for (int i = 0; i < n_img; i++) { double d, c = corr(emb + (size_t)i * E, ref_e + (size_t)i * E, E, &d); if (c < worst) worst = c; }
    printf("image %dx%d -> %dx%d tokens, encoded in %.2f s | embeddings corr %.6f (worst token %.6f) maxdiff %.4f\n",
           w, h, nx, ny, te, ce, worst, dmax);

    metalmoe *m = metalmoe_load(argv[1], 4096);
    // REF_EMB: the language model on llama.cpp's image rows, to separate the encoder from the M-RoPE path
    if (getenv("REF_EMB")) { memcpy(emb, ref_e, (size_t)n_img * E * sizeof(float)); printf("language model on llama.cpp's image rows\n"); }
    size_t eb = (size_t)n_img * E * sizeof(float);
    float *emb2 = malloc(eb), *junk = calloc(1, eb);
    memcpy(emb2, emb, eb);
    if (!m || metalmoe_gpu_init(m) || metalmoe_add_image(m, emb, nx, ny)) return 1;
    float *a = metalmoe_eval_gpu(m, toks, n);
    if (!a) return 1;
    float *first = malloc(nv * sizeof(float));
    memcpy(first, a, nv * sizeof(float));
    metalmoe_gpu_reset(m);
    if (metalmoe_add_image(m, junk, nx, ny)) return 1;   // queued, never evaluated: the request stopped
    metalmoe_clear_images(m);
    if (metalmoe_add_image(m, emb2, nx, ny) || !(a = metalmoe_eval_gpu(m, toks, n))) return 1;
    int same = !memcmp(a, first, nv * sizeof(float));
    printf("after a cleared stale image: logits %s\n", same ? "identical" : "DIFFER");
    double cl = corr(a, ref, nv, &dmax);
    int ia = argmax(a, nv), ib = argmax(ref, nv);
    printf("%d tokens (%d image) | logits corr %.6f maxdiff %.3f | top ours %d llama %d\n", n, n_img, cl, dmax, ia, ib);
    // tolerances: the encoder runs f32 here, bf16-ish on llama's Metal; the last logits of a text-only prompt of 405
    // tokens already correlate only 0.96 between the two engines (prefill blocks, router near ties of the Q4 model)
    int ok = same && ce > 0.999 && worst > 0.97 && cl > 0.95 && (ia == ib || fabs(ref[ia] - ref[ib]) < 0.5);
    printf("%s\n", ok ? "OK" : "FAIL");
    return !ok;
}
