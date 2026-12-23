// DSpark drafter of Inkling 2 (mtp.safetensors of thinkingmachines/Inkling-2-Mini): proposes up to 7 tokens after an
// anchor in one pass over the block [anchor, mask × 7], reading the target's residual stream at 4 layer visits.
// Weights stay bf16 in the mmap'd file. CPU reference with ink2_step; on the GPU (after ink2_gpu_init) speculative
// decoding with ink2_spec_next.
#ifndef INK2_DSPARK_H
#define INK2_DSPARK_H
#include "inkling2.h"
#include <stdint.h>

#define INK2_DSPARK_MAX 7
typedef struct ink2_dspark ink2_dspark;
// CPU: also makes ink2_step capture the taps the drafter reads. GPU (m after ink2_gpu_init): every ink2_eval_gpu then
// feeds the drafter's context. Drafts per step: as many as pay, 0-3 (INK2_DRAFT=n: always n, 1-7). NULL on error.
ink2_dspark *ink2_dspark_load(ink2 *m, const char *path);
// CPU: after ink2_step evaluated the token at pos: its context K/V and Markov state, from the captured taps
void ink2_dspark_ctx(ink2_dspark *d, int pos);
// the n (<= INK2_DSPARK_MAX) tokens after anchor, the token at pos that the target has not evaluated yet;
// positions before pos need their context. Greedy. Returns n, or 0 when pos is 0 or past the context.
int ink2_dspark_draft(ink2_dspark *d, int32_t anchor, int pos, int n, int32_t *out);
// GPU speculative step: evaluates tok (not yet evaluated) with the drafts after it; out: the accepted drafts and the
// next token (not evaluated), as metalmoe_spec_next. Each token is the target's own pick: greedy, or with
// ink2_dspark_sampling the sample metalmoe_sample gives plain decoding at that position. Returns the count, -1 on error.
int ink2_spec_next(ink2_dspark *d, int32_t tok, int32_t out[INK2_DSPARK_MAX + 1]);
void ink2_dspark_sampling(ink2_dspark *d, float temp, float min_p, int top_k, float top_p, uint64_t seed);
// verify steps and the tokens they gave since load
void ink2_dspark_stats(const ink2_dspark *d, long *steps, long *tokens);
#endif
