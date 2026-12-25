// Qwen4-35B-A3B (arch "qwen4exp") inference, written from scratch. CPU reference path.
#pragma once
#include "gguf.h"
#include "tokenizer.h"
#include <stdint.h>
#include <stdio.h>

typedef struct metalmoe metalmoe;

// path: first shard (…-00001-of-0000N.gguf) or a single-file model. n_ctx: max positions.
size_t metalmoe_free_memory(void);   // bytes macOS can hand out: free, file and purgeable pages
metalmoe *metalmoe_load(const char *path, int n_ctx);
const tokenizer *metalmoe_tok(const metalmoe *m);
int metalmoe_n_vocab(const metalmoe *m);
// Run one token at position m->n_past (appended), return pointer to logits [n_vocab] (valid until next call).
float *metalmoe_step(metalmoe *m, int32_t token);
int metalmoe_n_past(const metalmoe *m);
uint64_t metalmoe_weights_key(const metalmoe *m);   // 0, or a hash of the METALMOE_ABLATE edit: changes the outputs
void metalmoe_reset(metalmoe *m);

// Optional multi-token prediction layer (the MTP GGUF), before metalmoe_gpu_init. 0 on success.
int metalmoe_load_mtp(metalmoe *m, const char *path);

// Metal path (metalmoe_metal.m): same contract as metalmoe_step, state kept on the GPU side.
int metalmoe_gpu_init(metalmoe *m);
float *metalmoe_step_gpu(metalmoe *m, int32_t token);
// Evaluate n tokens (prefill in blocks), return the logits after the last one.
float *metalmoe_eval_gpu(metalmoe *m, const int32_t *toks, int n);
void metalmoe_gpu_prof_dump(void);   // per-stage GPU time when METALMOE_PROF=1
void metalmoe_gpu_reset(metalmoe *m);
// The image encoder (vit.h) in the mmproj GGUF, after metalmoe_gpu_init; NULL if it cannot be opened, exits if it is another's
struct vit *metalmoe_vit(metalmoe *m, const char *mmproj);
// Image embeddings [nx * ny][n_embd] (vit_encode), owned by the engine from here (freed with free()): on the GPU
// path the next run of nx * ny <|image_pad|> tokens takes them instead of the token embeddings, with M-RoPE positions
// (t, t + y, t + x); the text after it continues from t + max(nx, ny). Bound in order, one per run of image_pad.
// 0, or -1 if this model has no <|image_pad|> token.
int metalmoe_add_image(metalmoe *m, float *embd, int nx, int ny);
// Drop the images added but not evaluated yet: a request that stopped before its image cells must not hand them to
// the next one.
void metalmoe_clear_images(metalmoe *m);
// Test hook: the next GPU command buffer counts as failed (eval and spec_next recover by replaying the history).
void metalmoe_gpu_fail_next(void);
// Router record of the last evaluation of position pos, CPU or GPU path: the smallest margin p_K - p_{K+1} over the
// layers and, in route if not NULL, a signature of the experts chosen at every layer. Two paths whose signatures
// differ where the margin is below METALMOE_ROUTER_TIE (float32 order noise reaches ~1e-6) diverge legitimately from there.
#define METALMOE_ROUTER_TIE 2e-6f
float metalmoe_router_margin(const metalmoe *m, int pos, uint32_t *route);
float metalmoe_gpu_router_margin(const metalmoe *m, int pos, uint32_t *route);
// MTP layer over the last n positions of the previous block (n <= its size), entry i with token next[i]: the logits
// of the last entry, a draft for the token after next[n - 1]. Entries must cover every position, in order.
float *metalmoe_mtp_eval(metalmoe *m, const int32_t *next, int n);
// Speculative decoding with the MTP layer (metalmoe_load_mtp), and n-gram drafts when the last 3 tokens occurred before
// (METALMOE_NO_NGRAM: off). tok: the next token, chosen from the last logits and not evaluated yet. Writes the 1 to
// METALMOE_SPEC_MAX tokens that follow it to out and returns their count (-1 on error); the last one
// is not evaluated yet: pass it as the next tok. Every token is the target's choice, as in plain decoding: greedy, or
// with metalmoe_set_sampling the same samples metalmoe_sample gives plain decoding (exact speculative sampling).
#define METALMOE_SPEC_MAX 8   // = MV_MAX_T
int metalmoe_spec_next(metalmoe *m, int32_t tok, int32_t out[METALMOE_SPEC_MAX]);
// The token at position pos (metalmoe_n_past after evaluating the tokens before it) from its logits: greedy when
// temp <= 0, else a sample of softmax(logits / temp) fixed by (seed, pos), among the tokens whose probability is at
// least min_p times the largest (min_p <= 0: all), the top_k most likely (<= 0: all) and, of those, the fewest
// holding top_p of their probability (outside (0, 1): all; looks at the 1024 most likely at most). n: the vocabulary size.
int32_t metalmoe_sample(const float *logits, int n, float temp, float min_p, int top_k, float top_p, uint64_t seed, int pos);
// Sampling for metalmoe_spec_next, after metalmoe_gpu_init; temp 0 (the default): greedy.
void metalmoe_set_sampling(metalmoe *m, float temp, float min_p, int top_k, float top_p, uint64_t seed);
// Expert usage on the GPU path: [layer * n_expert + e] = tokens routed to expert e of layer, since metalmoe_gpu_init.
// Writable: zero it to start a new count.
uint32_t *metalmoe_gpu_expert_counts(metalmoe *m);
// Expert cache (METALMOE_EXPERT_CACHE_GB): routings served, experts loaded on a miss, pool slots, experts prefetched and
// how many of those were then picked (pre and pre_used may be NULL). All zero when off.
void metalmoe_gpu_expert_cache_stats(const metalmoe *m, uint64_t *hits, uint64_t *loads, int *slots, uint64_t *pre, uint64_t *pre_used);
// Routings served by the shadow experts (METALMOE_SHADOW) because their expert was not in the pool. Zero when off.
uint64_t metalmoe_gpu_expert_shadowed(const metalmoe *m);
// Snapshot of the GPU path at n_past: recurrent states, PLE history and, with kv, the K/V and indexer rows before it.
// metalmoe_gpu_restore returns to it (n_past and token history included; rows after it are rewritten as they are evaluated
// again). Without kv the rows are not saved: restore only while the history still starts with the snapshot's tokens
// and was not reset or restored elsewhere since. NULL / -1 on failure (a failed restore resets the state).
typedef struct metalmoe_snap metalmoe_snap;
metalmoe_snap *metalmoe_gpu_snap(metalmoe *m, int kv);
int metalmoe_gpu_restore(metalmoe *m, const metalmoe_snap *s);
void metalmoe_snap_free(metalmoe_snap *s);
int metalmoe_snap_n(const metalmoe_snap *s, const int32_t **tokens);   // its positions; tokens: their ids, if not NULL
// To a file and back. Reading checks the size against this model's layout and the token
// ids; it cannot tell two models of the same shape apart, so keep files per model. -1 / NULL on failure.
int metalmoe_snap_write(const metalmoe_snap *s, FILE *f);
metalmoe_snap *metalmoe_snap_read(metalmoe *m, FILE *f);
// Test hook: install GPU engine g (NULL: none) and return the previous one; engines are independent, the token
// history and n_past are the model's.
void *metalmoe_gpu_swap(metalmoe *m, void *g);
