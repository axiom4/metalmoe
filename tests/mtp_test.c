// MTP layer check: greedy decode on the target, the MTP layer drafting each next token; prints the acceptance rate
// (the share of drafts equal to the target's own next token) and the drafts of the first positions.
// usage: mtp_test model-00001.gguf mtp.gguf [n_gen] [prompt]
#include "metalmoe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: mtp_test model-00001.gguf mtp.gguf [n_gen] [prompt]\n"); return 1; }
    int n_gen = argc > 3 ? atoi(argv[3]) : 64;
    const char *prompt = argc > 4 ? argv[4] : "The history of the Roman Empire begins with";
    metalmoe *m = metalmoe_load(argv[1], 4096);
    if (!m || metalmoe_load_mtp(m, argv[2]) || metalmoe_gpu_init(m)) return 1;
    int32_t toks[4096];
    int n = tok_encode(metalmoe_tok(m), prompt, (int)strlen(prompt), toks, 512, 1), nv = metalmoe_n_vocab(m);
    float *lg = metalmoe_eval_gpu(m, toks, n);
    toks[n] = argmax(lg, nv);
    // entries 0..n-1: (h_i, token i+1); the last one drafts token n+1
    int draft = argmax(metalmoe_mtp_eval(m, toks + 1, n), nv), ok = 0;
    for (int g = 0; g < n_gen; g++) {
        int p = n + g;                       // toks[p] is known, not yet evaluated
        lg = metalmoe_eval_gpu(m, &toks[p], 1);
        toks[p + 1] = argmax(lg, nv);
        ok += draft == toks[p + 1];
        if (g < 8) printf("pos %d draft %d target %d %s\n", p - 1, draft, toks[p + 1], draft == toks[p + 1] ? "ok" : "");
        draft = argmax(metalmoe_mtp_eval(m, &toks[p + 1], 1), nv);   // entry p: (h_p, token p+1)
    }
    printf("accept %d/%d = %.1f%%\n", ok, n_gen, 100.0 * ok / n_gen);
    return 0;
}
