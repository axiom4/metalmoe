// GPU error recovery: a command buffer failure injected mid-decode must not change the generated tokens, with an
// image in the prompt too; a state restored from a snapshot holding image cells (their image not here) is dropped.
// usage: recover_test model-00001.gguf [mtp.gguf]
#include "qwen4.h"
#include "qwen4_internal.h"
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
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
    // an image (2 x 2 cells: token embedding rows, so activations stay ordinary): replayed from its rows after a failure
    const char *ip = "<|im_start|>user\n<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>"
                     "What is this?<|im_end|>\n<|im_start|>assistant\n";
    int32_t it[256]; int ni = tok_encode(qwen4_tok(m), ip, (int)strlen(ip), it, 256, 1);
    size_t eb = 4 * (size_t)m->n_embd * sizeof(float);
    float *rows = malloc(eb);
    size_t rb = row_bytes(m->tok_embd.type, m->n_embd);
    for (int k = 0; k < 4; k++) dequant_row(m->tok_embd.type, (const uint8_t *)m->tok_embd.d + (size_t)(1000 + 2000 * k) * rb, rows + (size_t)k * m->n_embd, m->n_embd);
    #define IMG() ({ float *e = malloc(eb); memcpy(e, rows, eb); qwen4_add_image(m, e, 2, 2); })
    ok = !IMG() && !run(m, it, ni, 0, 0, ref) && !IMG() && !run(m, it, ni, 1, 0, got) && !memcmp(ref, got, sizeof ref);
    printf("image prompt: %s after injected failure\n", ok ? "identical" : "DIFFERENT");
    bad |= !ok;
    // restored from a snapshot, the image gone (another conversation ran in between): recovery refuses
    qwen4_gpu_reset(m);
    qwen4_snap *s = !IMG() && qwen4_eval_gpu(m, it, ni) ? qwen4_gpu_snap(m, 1) : NULL;
    qwen4_gpu_reset(m);
    ok = s && qwen4_eval_gpu(m, toks, n) && !qwen4_gpu_restore(m, s);
    qwen4_gpu_fail_next();
    ok = ok && !qwen4_step_gpu(m, ref[0]) && qwen4_n_past(m) == 0;
    printf("restored image cells: %s\n", ok ? "state dropped" : "WRONG (replayed without the image)");
    bad |= !ok;
    qwen4_snap_free(s);
    printf(bad ? "MISMATCH\n" : "OK\n");
    return bad;
}
