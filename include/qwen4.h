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

// Metal path (qwen4_metal.m): same contract as qwen4_step, state kept on the GPU side.
int qwen4_gpu_init(qwen4 *m);
float *qwen4_step_gpu(qwen4 *m, int32_t token);
// Evaluate n tokens (prefill in blocks), return the logits after the last one.
float *qwen4_eval_gpu(qwen4 *m, const int32_t *toks, int n);
void qwen4_gpu_prof_dump(void);   // per-stage GPU time when QWEN4_PROF=1
void qwen4_gpu_reset(qwen4 *m);
