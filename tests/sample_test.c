// qwen4_sample: greedy at temp 0; at temp t, token frequencies over many positions follow softmax(logits / t)
// (chi-square over 5 tokens, 200000 draws); a sample depends only on (seed, pos); min-p drops the unlikely tokens.
#include "qwen4.h"
#include <math.h>
#include <stdio.h>

int main(void) {
    const float x[5] = { 2.0f, 1.0f, 0.5f, 0.0f, -1.0f };
    const float t = 0.7f; const int N = 200000;
    int cnt[5] = { 0 }, bad = 0;
    double p[5], z = 0, chi = 0;
    for (int i = 0; i < 5; i++) z += p[i] = exp(x[i] / t);
    for (int pos = 0; pos < N; pos++) cnt[qwen4_sample(x, 5, t, 0, 42, pos)]++;
    for (int i = 0; i < 5; i++) { double e = N * p[i] / z; chi += (cnt[i] - e) * (cnt[i] - e) / e; printf("token %d: %6d vs %8.1f\n", i, cnt[i], e); }
    printf("chi-square %.2f (4 dof, p = 0.001 at 18.47)\n", chi);
    bad |= chi > 18.47;
    bad |= qwen4_sample(x, 5, 0, 0, 42, 7) != 0;                                   // greedy
    bad |= qwen4_sample(x, 5, t, 0, 42, 123) != qwen4_sample(x, 5, t, 0, 42, 123);   // deterministic
    int differ = 0;   // another seed: another stream
    for (int pos = 0; pos < 1000; pos++) differ += qwen4_sample(x, 5, t, 0, 42, pos) != qwen4_sample(x, 5, t, 0, 43, pos);
    bad |= differ < 300;
    // min-p 0.2: p1 / p0 = 0.24 stays, p2 / p0 = 0.12 and below never drawn
    int kept[5] = { 0 };
    for (int pos = 0; pos < 10000; pos++) kept[qwen4_sample(x, 5, t, 0.2f, 42, pos)]++;
    printf("min-p 0.2: %d %d %d %d %d\n", kept[0], kept[1], kept[2], kept[3], kept[4]);
    bad |= !kept[0] || !kept[1] || kept[2] || kept[3] || kept[4];
    printf("%s\n", bad ? "FAILED" : "OK");
    return bad;
}
