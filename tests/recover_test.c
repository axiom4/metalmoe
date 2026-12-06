// GPU error recovery: a command buffer failure injected mid-decode must not change the generated tokens.
// usage: recover_test model-00001.gguf [mtp.gguf]
#include "qwen4.h"
#include <stdio.h>
#include <string.h>

static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

enum { N_GEN = 24, FAIL_AT = 10 };

// greedy decode; fail: inject a failure before step FAIL_AT; spec: use qwen4_spec_next
static int run(qwen4 *m, const int32_t *toks, int n, int fail, int spec, int32_t *out) {
    int nv = qwen4_n_vocab(m);
    qwen4_gpu_reset(m);
    float *lg = qwen4_eval_gpu(m, toks, n);
    if (!lg) return -1;
    out[0] = argmax(lg, nv);
    for (int g = 1, step = 0; g < N_GEN; step++) {
        if (fail && step == FAIL_AT) qwen4_gpu_fail_next();
        if (spec) {
            int32_t o[QWEN4_SPEC_MAX]; int k = qwen4_spec_next(m, out[g - 1], o);
            if (k < 0) return -1;
            for (int i = 0; i < k && g < N_GEN; i++) out[g++] = o[i];
        } else {
            if (!(lg = qwen4_step_gpu(m, out[g - 1]))) return -1;
            out[g] = argmax(lg, nv); g++;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: recover_test model-00001.gguf [mtp.gguf]\n"); return 1; }
    qwen4 *m = qwen4_load(argv[1], 1024);
    if (!m || (argc > 2 && qwen4_load_mtp(m, argv[2])) || qwen4_gpu_init(m)) return 1;
    const char *prompt = "<|im_start|>user\nName three rivers in Europe.<|im_end|>\n<|im_start|>assistant\n";
    int32_t toks[256], ref[N_GEN], got[N_GEN];
    int n = tok_encode(qwen4_tok(m), prompt, (int)strlen(prompt), toks, 256, 1), bad = 0;
    for (int spec = 0; spec <= (argc > 2); spec++) {
        if (run(m, toks, n, 0, spec, ref) || run(m, toks, n, 1, spec, got)) { printf("%s: decode failed\n", spec ? "spec" : "plain"); return 1; }
        int same = 0; while (same < N_GEN && ref[same] == got[same]) same++;
        printf("%s: identical %d/%d after injected failure\n", spec ? "spec" : "plain", same, N_GEN);
        bad |= same < N_GEN;
    }
    // a failure during the first prefill: nothing to replay, retried from empty
    qwen4_gpu_reset(m); qwen4_gpu_fail_next();
    int ok = qwen4_eval_gpu(m, toks, n) && argmax(qwen4_step_gpu(m, ref[0]), qwen4_n_vocab(m)) == ref[1];
    printf("prefill failure: %s\n", ok ? "recovered" : "FAILED");
    bad |= !ok;
    printf(bad ? "MISMATCH\n" : "OK\n");
    return bad;
}
