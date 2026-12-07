// GPU snapshots: logits after restoring a snapshot (without and with K/V rows) equal those of the original run.
// usage: snap_test model-00001.gguf [mtp.gguf]
#include "metalmoe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int same(const float *a, const float *b, int n) { return memcmp(a, b, n * sizeof *a) == 0; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: snap_test model-00001.gguf [mtp.gguf]\n"); return 1; }
    metalmoe *m = metalmoe_load(argv[1], 1024);
    if (!m || (argc > 2 && metalmoe_load_mtp(m, argv[2])) || metalmoe_gpu_init(m)) return 1;
    const char *a = "<|im_start|>user\nName three rivers in Europe and say which country each one crosses.<|im_end|>\n",
               *x = "<|im_start|>assistant\nThe Danube, the Rhine and", *y = "<|im_start|>user\nSomething else entirely, longer than the rest.";
    int32_t ta[256], tx[64], ty[64];
    const tokenizer *t = metalmoe_tok(m);
    int na = tok_encode(t, a, (int)strlen(a), ta, 256, 1), nx = tok_encode(t, x, (int)strlen(x), tx, 64, 1),
        ny = tok_encode(t, y, (int)strlen(y), ty, 64, 1), nv = metalmoe_n_vocab(m), bad = 0;
    float *ref = malloc(nv * sizeof *ref), *lg;
    if (!metalmoe_eval_gpu(m, ta, na)) return 1;
    metalmoe_snap *s0 = metalmoe_gpu_snap(m, 0), *s1 = metalmoe_gpu_snap(m, 1);
    if (!s0 || !s1 || !(lg = metalmoe_eval_gpu(m, tx, nx))) return 1;
    memcpy(ref, lg, nv * sizeof *ref);
    // without K/V: rewind the same history, after positions past the snapshot were written
    int ok = !metalmoe_gpu_restore(m, s0) && metalmoe_n_past(m) == na && (lg = metalmoe_eval_gpu(m, tx, nx)) && same(lg, ref, nv);
    printf("rewind without K/V: %s\n", ok ? "identical" : "DIFFERENT");
    bad |= !ok;
    // with K/V: after another history overwrote the rows
    metalmoe_gpu_reset(m);
    ok = metalmoe_eval_gpu(m, ty, ny) && metalmoe_eval_gpu(m, ty, ny) && !metalmoe_gpu_restore(m, s1) && (lg = metalmoe_eval_gpu(m, tx, nx)) &&
         same(lg, ref, nv);
    printf("restore with K/V: %s\n", ok ? "identical" : "DIFFERENT");
    bad |= !ok;
    // through a file; a truncated one is refused
    FILE *f = tmpfile();
    metalmoe_snap *s2 = NULL;
    ok = f && !metalmoe_snap_write(s1, f) && !fseek(f, 0, SEEK_SET) && (s2 = metalmoe_snap_read(m, f)) && metalmoe_snap_n(s2, NULL) == na;
    metalmoe_gpu_reset(m);
    ok = ok && metalmoe_eval_gpu(m, ty, ny) && !metalmoe_gpu_restore(m, s2) && (lg = metalmoe_eval_gpu(m, tx, nx)) && same(lg, ref, nv);
    long len = f ? (fseek(f, 0, SEEK_END), ftell(f)) : 0;
    ok = ok && !ftruncate(fileno(f), len / 2) && !fseek(f, 0, SEEK_SET) && !metalmoe_snap_read(m, f);
    printf("through a file: %s\n", ok ? "identical, truncation refused" : "WRONG");
    bad |= !ok;
    metalmoe_snap_free(s2);
    if (f) fclose(f);
    metalmoe_snap_free(s0); metalmoe_snap_free(s1);
    printf(bad ? "MISMATCH\n" : "OK\n");
    return bad;
}
