// Qwen4-35B-A3B (arch "qwen4exp") inference, written from scratch. CPU reference path.
#pragma once
#include "gguf.h"
#include "tokenizer.h"
#include <stdint.h>

typedef struct qwen4 qwen4;

// path: first shard (…-00001-of-0000N.gguf) or a single-file model. n_ctx: max positions.
qwen4 *qwen4_load(const char *path, int n_ctx);
const tokenizer *qwen4_tok(const qwen4 *m);
int qwen4_n_vocab(const qwen4 *m);
// Run one token at position m->n_past (appended), return pointer to logits [n_vocab] (valid until next call).
float *qwen4_step(qwen4 *m, int32_t token);
int qwen4_n_past(const qwen4 *m);
void qwen4_reset(qwen4 *m);

// Optional multi-token prediction layer (the MTP GGUF), before qwen4_gpu_init. 0 on success.
int qwen4_load_mtp(qwen4 *m, const char *path);

// Metal path (qwen4_metal.m): same contract as qwen4_step, state kept on the GPU side.
int qwen4_gpu_init(qwen4 *m);
float *qwen4_step_gpu(qwen4 *m, int32_t token);
// Evaluate n tokens (prefill in blocks), return the logits after the last one.
float *qwen4_eval_gpu(qwen4 *m, const int32_t *toks, int n);
void qwen4_gpu_prof_dump(void);   // per-stage GPU time when QWEN4_PROF=1
void qwen4_gpu_reset(qwen4 *m);
// MTP layer over the last n positions of the previous block (n <= its size), entry i with token next[i]: the logits
// of the last entry, a draft for the token after next[n - 1]. Entries must cover every position, in order.
float *qwen4_mtp_eval(qwen4 *m, const int32_t *next, int n);
// Greedy speculative decoding with the MTP layer (qwen4_load_mtp). tok: the next token, chosen from the last logits and
// not evaluated yet. Writes the 1 or 2 tokens that follow it to out and returns their count (-1 on error); the last one
// is not evaluated yet: pass it as the next tok. Every token is the target's greedy choice, as in plain greedy decoding.
int qwen4_spec_next(qwen4 *m, int32_t tok, int32_t out[2]);
