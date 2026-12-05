// decode at long context: prefill N, step M tokens; compare with one blocked prefill of N + M
// usage: decode_long model-00001.gguf text-file
#include "qwen4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
    FILE *f = fopen(argv[2], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *text = malloc(n + 1); fread(text, 1, n, f); text[n] = 0;
    qwen4 *m = qwen4_load(argv[1], 32768); qwen4_gpu_init(m);
    int nv = qwen4_n_vocab(m), M = 32; int32_t *toks = malloc((n + 16) * 4);
    int nt = tok_encode(qwen4_tok(m), text, (int)n, toks, (int)n + 16, 1), N = nt - M;
    qwen4_eval_gpu(m, toks, 64);
    qwen4_gpu_reset(m);
    float *a = malloc(nv * 4); memcpy(a, qwen4_eval_gpu(m, toks, nt), nv * 4);
    qwen4_gpu_reset(m); qwen4_eval_gpu(m, toks, N);
    float *b = NULL; double t0 = now();
    for (int i = N; i < nt; i++) b = qwen4_step_gpu(m, toks[i]);
    double dt = now() - t0;
    double ma = 0, mb = 0, sab = 0, sa = 0, sb = 0; int ia = 0, ib = 0;
    for (int j = 0; j < nv; j++) { ma += a[j]; mb += b[j]; if (a[j] > a[ia]) ia = j; if (b[j] > b[ib]) ib = j; }
    ma /= nv; mb /= nv;
    for (int j = 0; j < nv; j++) { double x = a[j] - ma, y = b[j] - mb; sab += x * y; sa += x * x; sb += y * y; }
    printf("context %d | decode %.1f tok/s | blocked vs decode corr %.6f argmax %d/%d\n", nt, M / dt, sab / sqrt(sa * sb), ia, ib);
    return 0;
}
