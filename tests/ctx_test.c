// n_ctx must not change the logits: the same 3000-token prompt (past the QSA budget, so pools are selected) at n_ctx 8192
// and at 140000, past the 131072 positions the pool selection once held in threadgroup memory.
// usage: ctx_test model-00001.gguf text-file
#include "metalmoe.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *last_logits(const char *model, const int32_t *t, int n, int n_ctx) {
    metalmoe *m = metalmoe_load(model, n_ctx);
    if (!m || metalmoe_gpu_init(m)) exit(1);
    float *lg = metalmoe_eval_gpu(m, t, n);
    if (!lg) { fprintf(stderr, "eval failed at n_ctx %d\n", n_ctx); exit(1); }
    float *r = malloc(sizeof(float) * metalmoe_n_vocab(m));
    memcpy(r, lg, sizeof(float) * metalmoe_n_vocab(m));
    return r;   // the model stays loaded: there is no free, and the process ends next
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: ctx_test model-00001.gguf text-file\n"); return 1; }
    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 1; }
    static char txt[1 << 20];
    size_t len = fread(txt, 1, sizeof txt, f); fclose(f);
    gguf g; if (gguf_open(&g, argv[1])) return 1;
    tokenizer *tk = tok_load(&g);
    static int32_t t[1 << 18];
    int n = tok_encode(tk, txt, (int)len, t, 1 << 18, 0);
    if (n < 0) n = -n > (1 << 18) ? 1 << 18 : -n;
    if (n > 3000) n = 3000;
    if (n < 2100) { fprintf(stderr, "need a text of at least 2100 tokens (got %d)\n", n); return 1; }
    float *a = last_logits(argv[1], t, n, 8192), *b = last_logits(argv[1], t, n, 140000);
    double md = 0;
    for (int i = 0; i < tok_n_vocab(tk); i++) md = fmax(md, fabs(a[i] - b[i]));
    printf("%d tokens, n_ctx 8192 vs 140000: maxdiff %g %s\n", n, md, md == 0 ? "OK" : "MISMATCH");
    return md != 0;
}
