// blocks of T = 2..4 vs one block: logits after 16 + T tokens must match
// usage: block_test model-00001.gguf
#include "qwen4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
int main(int argc, char **argv) {
    qwen4 *m = qwen4_load(argv[1], 4096); qwen4_gpu_init(m);
    const char *p = "<|im_start|>user\nWrite a short poem about the sea and the wind, please.<|im_end|>\n<|im_start|>assistant\n";
    int32_t toks[256]; int nt = tok_encode(qwen4_tok(m), p, (int)strlen(p), toks, 256, 1), nv = qwen4_n_vocab(m);
    float *a = malloc(nv * 4);
    for (int T = 2; T <= 4; T++) {
        qwen4_gpu_reset(m); memcpy(a, qwen4_eval_gpu(m, toks, 16 + T), nv * 4);
        qwen4_gpu_reset(m); qwen4_eval_gpu(m, toks, 16); float *b = qwen4_eval_gpu(m, toks + 16, T);
        double sa = 0, sb = 0, sab = 0, ma = 0, mb = 0;
        for (int i = 0; i < nv; i++) { ma += a[i]; mb += b[i]; } ma /= nv; mb /= nv;
        for (int i = 0; i < nv; i++) { sa += (a[i]-ma)*(a[i]-ma); sb += (b[i]-mb)*(b[i]-mb); sab += (a[i]-ma)*(b[i]-mb); }
        printf("T=%d (nt %d) corr %.6f\n", T, nt, sab / sqrt(sa * sb));
    }
    return 0;
}
