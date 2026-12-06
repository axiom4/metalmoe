// Qwen4-35B-A3B (arch "qwen4exp") inference, written from scratch. CPU reference path.
#pragma once
#include "gguf.h"
#include "tokenizer.h"
#include <stdint.h>
#include <stdio.h>

typedef struct qwen4 qwen4;

// path: first shard (…-00001-of-0000N.gguf) or a single-file model. n_ctx: max positions.
qwen4 *qwen4_load(const char *path, int n_ctx);
const tokenizer *qwen4_tok(const qwen4 *m);
int qwen4_n_vocab(const qwen4 *m);
// Run one token at position m->n_past (appended), return pointer to logits [n_vocab] (valid until next call).
float *qwen4_step(qwen4 *m, int32_t token);
int qwen4_n_past(const qwen4 *m);
uint64_t qwen4_weights_key(const qwen4 *m);   // 0, or a hash of the QWEN4_ABLATE edit: changes the outputs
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
// Image embeddings [nx * ny][n_embd] (vision_encode), owned by the engine from here (freed with free()): on the GPU
// path the next run of nx * ny <|image_pad|> tokens takes them instead of the token embeddings, with M-RoPE positions
// (t, t + y, t + x); the text after it continues from t + max(nx, ny). Bound in order, one per run of image_pad.
// 0, or -1 if this model has no <|image_pad|> token.
int qwen4_add_image(qwen4 *m, float *embd, int nx, int ny);
// Drop the images added but not evaluated yet: a request that stopped before its image cells must not hand them to
// the next one.
void qwen4_clear_images(qwen4 *m);
// Test hook: the next GPU command buffer counts as failed (eval and spec_next recover by replaying the history).
void qwen4_gpu_fail_next(void);
// Router record of the last evaluation of position pos, CPU or GPU path: the smallest margin p_K - p_{K+1} over the
// layers and, in route if not NULL, a signature of the experts chosen at every layer. Two paths whose signatures
// differ where the margin is below QWEN4_ROUTER_TIE (float32 order noise reaches ~1e-6) diverge legitimately from there.
#define QWEN4_ROUTER_TIE 2e-6f
float qwen4_router_margin(const qwen4 *m, int pos, uint32_t *route);
float qwen4_gpu_router_margin(const qwen4 *m, int pos, uint32_t *route);
// MTP layer over the last n positions of the previous block (n <= its size), entry i with token next[i]: the logits
// of the last entry, a draft for the token after next[n - 1]. Entries must cover every position, in order.
float *qwen4_mtp_eval(qwen4 *m, const int32_t *next, int n);
// Speculative decoding with the MTP layer (qwen4_load_mtp), and n-gram drafts when the last 3 tokens occurred before
// (QWEN4_NO_NGRAM: off). tok: the next token, chosen from the last logits and not evaluated yet. Writes the 1 to
// QWEN4_SPEC_MAX tokens that follow it to out and returns their count (-1 on error); the last one
// is not evaluated yet: pass it as the next tok. Every token is the target's choice, as in plain decoding: greedy, or
// with qwen4_set_sampling the same samples qwen4_sample gives plain decoding (exact speculative sampling).
#define QWEN4_SPEC_MAX 4   // = MV_MAX_T
int qwen4_spec_next(qwen4 *m, int32_t tok, int32_t out[QWEN4_SPEC_MAX]);
// The token at position pos (qwen4_n_past after evaluating the tokens before it) from its logits: greedy when
// temp <= 0, else a sample of softmax(logits / temp) fixed by (seed, pos), among the tokens whose probability is at
// least min_p times the largest (min_p <= 0: all), the top_k most likely (<= 0: all) and, of those, the fewest
// holding top_p of their probability (outside (0, 1): all; looks at the 1024 most likely at most). n: the vocabulary size.
int32_t qwen4_sample(const float *logits, int n, float temp, float min_p, int top_k, float top_p, uint64_t seed, int pos);
// Sampling for qwen4_spec_next, after qwen4_gpu_init; temp 0 (the default): greedy.
void qwen4_set_sampling(qwen4 *m, float temp, float min_p, int top_k, float top_p, uint64_t seed);
// Expert usage on the GPU path: [layer * n_expert + e] = tokens routed to expert e of layer, since qwen4_gpu_init.
// Writable: zero it to start a new count.
uint32_t *qwen4_gpu_expert_counts(qwen4 *m);
// Expert cache (QWEN4_EXPERT_CACHE_GB): routings served, experts loaded on a miss, pool slots, experts prefetched and
// how many of those were then picked (pre and pre_used may be NULL). All zero when off.
void qwen4_gpu_expert_cache_stats(const qwen4 *m, uint64_t *hits, uint64_t *loads, int *slots, uint64_t *pre, uint64_t *pre_used);
// Routings served by the shadow experts (QWEN4_SHADOW) because their expert was not in the pool. Zero when off.
uint64_t qwen4_gpu_expert_shadowed(const qwen4 *m);
// Snapshot of the GPU path at n_past: recurrent states, PLE history and, with kv, the K/V and indexer rows before it.
// qwen4_gpu_restore returns to it (n_past and token history included; rows after it are rewritten as they are evaluated
// again). Without kv the rows are not saved: restore only while the history still starts with the snapshot's tokens
// and was not reset or restored elsewhere since. NULL / -1 on failure (a failed restore resets the state).
typedef struct qwen4_snap qwen4_snap;
qwen4_snap *qwen4_gpu_snap(qwen4 *m, int kv);
int qwen4_gpu_restore(qwen4 *m, const qwen4_snap *s);
void qwen4_snap_free(qwen4_snap *s);
int qwen4_snap_n(const qwen4_snap *s, const int32_t **tokens);   // its positions; tokens: their ids, if not NULL
// To a file and back. Reading checks the size against this model's layout and the token
// ids; it cannot tell two models of the same shape apart, so keep files per model. -1 / NULL on failure.
int qwen4_snap_write(const qwen4_snap *s, FILE *f);
qwen4_snap *qwen4_snap_read(qwen4 *m, FILE *f);
// Test hook: install GPU engine g (NULL: none) and return the previous one; engines are independent, the token
// history and n_past are the model's.
void *qwen4_gpu_swap(qwen4 *m, void *g);
