// Last-token logits after a long prompt: llama.cpp (Metal, batched) vs our blocked prefill, with the default
// attention and with the masked dense walk (METALMOE_FA_DENSE). Run one after the other.
// usage: ref_prefill_test model-00001.gguf text-file
#include "metalmoe.h"
#include "llama.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

int main(int argc, char **argv) {
    FILE *f = fopen(argv[2], "rb"); if (!f) return 1;
    fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
    char *text = malloc(len + 1); fread(text, 1, len, f); text[len] = 0; fclose(f);
    gguf g; gguf_open(&g, argv[1]);
    tokenizer *t = tok_load(&g);
    int32_t *toks = malloc((len + 16) * sizeof *toks);
    int n = tok_encode(t, text, (int)len, toks, (int)len + 16, 1), n_ctx = n < 8192 ? 8192 : (n + 255) / 256 * 256;

    llama_backend_init();
    struct llama_model *lm = llama_model_load_from_file(argv[1], llama_model_default_params());
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = 512; cp.n_ubatch = 512;
    struct llama_context *lc = llama_init_from_model(lm, cp);
    int nv = llama_vocab_n_tokens(llama_model_get_vocab(lm));
    for (int i = 0; i < n; i += 512) {
        int c = n - i < 512 ? n - i : 512;
        if (llama_decode(lc, llama_batch_get_one(toks + i, c))) { fprintf(stderr, "decode failed\n"); return 1; }
    }
    float *ref = malloc(nv * sizeof(float));
    memcpy(ref, llama_get_logits_ith(lc, -1), nv * sizeof(float));
    llama_free(lc); llama_model_free(lm); llama_backend_free();

    metalmoe *m = metalmoe_load(argv[1], n_ctx);
    if (!m || metalmoe_gpu_init(m)) return 1;
    for (int k = 0; k < 2; k++) {
        if (k) setenv("METALMOE_FA_DENSE", "1", 1);
        metalmoe_gpu_reset(m);
        float *a = metalmoe_eval_gpu(m, toks, n);
        double sa = 0, sb = 0, sab = 0, ma = 0, mb = 0;
        for (int j = 0; j < nv; j++) { ma += a[j]; mb += ref[j]; }
        ma /= nv; mb /= nv;
        for (int j = 0; j < nv; j++) { sa += (a[j] - ma) * (a[j] - ma); sb += (ref[j] - mb) * (ref[j] - mb); sab += (a[j] - ma) * (ref[j] - mb); }
        printf("%d tokens | ours (%s) vs llama.cpp: corr %.6f argmax %d/%d\n", n, k ? "dense fa" : "default", sab / sqrt(sa * sb),
               argmax(a, nv), argmax(ref, nv));
    }
    return 0;
}
