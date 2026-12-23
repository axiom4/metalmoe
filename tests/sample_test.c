// metalmoe_sample: greedy at temp 0; at temp t, token frequencies over many positions follow softmax(logits / t)
// (chi-square over 5 tokens, 200000 draws); a sample depends only on (seed, pos); min-p, top-k and top-p drop the unlikely tokens.
// On vocabularies of 5 to 200058 tokens, with and without ties: the same token as the definition gives with a full sort.
#include "metalmoe.h"
#include "gpu_params.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int desc(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return (x < y) - (x > y); }
// the definition, s: x sorted
static int32_t plain(const float *x, const float *s, int n, float t, float min_p, int top_k, float top_p, uint64_t seed, int pos) {
    float it = 1.0f / t, lo = -INFINITY, bv = -INFINITY, y = -INFINITY; int b = 0, k = top_k > 0 && top_k < n ? top_k : n;
    if (min_p > 0) lo = s[0] * it + logf(min_p);
    if (top_p < 1) {
        if (k > TOPP_MAX) k = TOPP_MAX;
        float y0 = s[0] * it, z = 0, c = 0;
        for (int i = 0; i < k; i++) z += expf(s[i] * it - y0);
        for (int i = 0; i < k; i++) { y = s[i] * it; c += expf(y - y0); if (c >= top_p * z) break; }
    } else y = s[k - 1] * it;
    lo = fmaxf(lo, y);
    for (int i = 0; i < n; i++) {
        float v = x[i] * it;
        if (v < lo) continue;
        v += gumbel_noise((uint32_t)seed, (uint32_t)(seed >> 32), (uint32_t)pos, (uint32_t)i);
        if (v > bv) bv = v, b = i;
    }
    return b;
}
static int same_as_plain(void) {
    static const int N[] = { 5, 63, 64, 1000, 200058 };
    static const struct { float t, mp; int k; float p; } S[] = { { 0.6f, 0.05f, 20, 0.95f }, { 1, 0.005f, 0, 1 }, { 0.7f, 0, 0, 0.9f }, { 0.7f, 0, 1, 1 }, { 2, 0, 5000, 1 }, { 1.5f, 0.01f, 2000, 0.5f } };
    int bad = 0, cnt = 0;
    for (int c = 0; c < 10; c++) {   // even: distinct values; odd: many ties
        int n = N[c / 2], g = 0;
        float *x = malloc(n * sizeof *x), *s = malloc(n * sizeof *s);
        for (int i = 0; i < n; i++) { x[i] = 3 * gumbel_noise(7, c, 0, i); if (c & 1) x[i] = roundf(x[i]); if (x[i] > x[g]) g = i; }
        memcpy(s, x, n * sizeof *s); qsort(s, n, sizeof *s, desc);
        bad += metalmoe_sample(x, n, 0, 0, 0, 1, 1, 0) != g;   // greedy: the first of the largest
        for (int k = 0; k < 6; k++) for (int pos = 0; pos < 20; pos++, cnt++)
            bad += metalmoe_sample(x, n, S[k].t, S[k].mp, S[k].k, S[k].p, 99, pos) != plain(x, s, n, S[k].t, S[k].mp, S[k].k, S[k].p, 99, pos);
        free(x); free(s);
    }
    printf("against a full sort: %d of %d samples differ\n", bad, cnt);
    return bad;
}

int main(void) {
    const float x[5] = { 2.0f, 1.0f, 0.5f, 0.0f, -1.0f };
    const float t = 0.7f; const int N = 200000;
    int cnt[5] = { 0 }, bad = 0;
    double p[5], z = 0, chi = 0;
    for (int i = 0; i < 5; i++) z += p[i] = exp(x[i] / t);
    for (int pos = 0; pos < N; pos++) cnt[metalmoe_sample(x, 5, t, 0, 0, 1, 42, pos)]++;
    for (int i = 0; i < 5; i++) { double e = N * p[i] / z; chi += (cnt[i] - e) * (cnt[i] - e) / e; printf("token %d: %6d vs %8.1f\n", i, cnt[i], e); }
    printf("chi-square %.2f (4 dof, p = 0.001 at 18.47)\n", chi);
    bad |= chi > 18.47;
    bad |= metalmoe_sample(x, 5, 0, 0, 0, 1, 42, 7) != 0;                                   // greedy
    bad |= metalmoe_sample(x, 5, t, 0, 0, 1, 42, 123) != metalmoe_sample(x, 5, t, 0, 0, 1, 42, 123);   // deterministic
    int differ = 0;   // another seed: another stream
    for (int pos = 0; pos < 1000; pos++) differ += metalmoe_sample(x, 5, t, 0, 0, 1, 42, pos) != metalmoe_sample(x, 5, t, 0, 0, 1, 43, pos);
    bad |= differ < 300;
    // min-p 0.2: p1 / p0 = 0.24 stays, p2 / p0 = 0.12 and below never drawn
    int kept[5] = { 0 };
    for (int pos = 0; pos < 10000; pos++) kept[metalmoe_sample(x, 5, t, 0.2f, 0, 1, 42, pos)]++;
    printf("min-p 0.2: %d %d %d %d %d\n", kept[0], kept[1], kept[2], kept[3], kept[4]);
    bad |= !kept[0] || !kept[1] || kept[2] || kept[3] || kept[4];
    // p = .700 .168 .082 .040 .010: top-k 2 keeps 0, 1; top-p 0.9 keeps 0..2 (.868 < .9); top-k 3 then top-p 0.85
    // keeps 0, 1 (.737 then .914 of the three)
    const struct { int k; float p; int n; } tk[3] = { { 2, 1, 2 }, { 0, 0.9f, 3 }, { 3, 0.85f, 2 } };
    for (int c = 0; c < 3; c++) {
        int got[5] = { 0 };
        for (int pos = 0; pos < 10000; pos++) got[metalmoe_sample(x, 5, t, 0, tk[c].k, tk[c].p, 42, pos)]++;
        printf("top-k %d top-p %.2f: %d %d %d %d %d\n", tk[c].k, tk[c].p, got[0], got[1], got[2], got[3], got[4]);
        for (int i = 0; i < 5; i++) bad |= (got[i] > 0) != (i < tk[c].n);
    }
    bad |= same_as_plain() != 0;
    printf("%s\n", bad ? "FAILED" : "OK");
    return bad;
}
