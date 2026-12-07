// metalmoe_sample: greedy at temp 0; at temp t, token frequencies over many positions follow softmax(logits / t)
// (chi-square over 5 tokens, 200000 draws); a sample depends only on (seed, pos); min-p, top-k and top-p drop the unlikely tokens.
#include "metalmoe.h"
#include <math.h>
#include <stdio.h>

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
    printf("%s\n", bad ? "FAILED" : "OK");
    return bad;
}
