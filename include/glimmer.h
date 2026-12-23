// Muse Glimmer 1.5 (GGUF architecture "muse-glimmer", e.g. Muse-Glimmer-1.5-30B): dense transformer, 3 sliding-window
// layers (RoPE) then 1 global layer (no RoPE), GQA with a sigmoid output gate, pre and post norms, SwiGLU FFN,
// logits scaled then tanh-capped. Metal only (src/glimmer.m); llama.cpp is the reference (tests/glim_logits_test.c).
// Reference: llama.cpp src/models/muse-glimmer.cpp.
#pragma once
#include "tokenizer.h"
#include "vit.h"
#include <stdint.h>
#include <stdio.h>

typedef struct glim glim;

int glim_is_model(const char *path);              // the GGUF's architecture is muse-glimmer
// weights mapped, Metal ready; NULL on error. mmproj: the GGUF of the image encoder, or NULL
glim *glim_load(const char *path, const char *mmproj, int n_ctx);
void glim_reset(glim *m);                         // back to an empty context
const tokenizer *glim_tok(const glim *m);
int glim_n_vocab(const glim *m);
int glim_n_past(const glim *m);
vit *glim_vit(const glim *m);                     // the image encoder, NULL without one; its cells are <|patch|> tokens
float *glim_eval_gpu(glim *m, const int32_t *tok, int n);   // n tokens at glim_n_past; logits of the last, NULL on error
// Speculative step with n-gram drafts (METALMOE_NO_NGRAM: none). h[0..n): every token so far (image cells: any id < 0), the
// last one chosen but not evaluated (n == n_past + 1). Writes the 1 .. GLIM_SPEC_MAX tokens that follow to out, all but the
// last evaluated, and returns their count (-1 on error): the samples metalmoe_sample gives with the same settings, up to
// rounding in near ties.
#define GLIM_SPEC_MAX 32
int glim_spec_next(glim *m, const int32_t *h, int n, float temp, float min_p, int top_k, float top_p, uint64_t seed, int32_t *out);
void glim_prof_dump(void);                                  // METALMOE_PROF=1: GPU time per stage since the last dump

// GPU state snapshots for a prompt cache (the K/V rows are the whole state). kv = 0: just the position, restorable
// while rows below it are untouched (rewinding the same conversation); kv = 1: the rows too, restorable after anything.
typedef struct glim_snap glim_snap;
glim_snap *glim_gpu_snap(glim *m, int kv);
int glim_gpu_restore(glim *m, const glim_snap *s);   // 0 when restored
void glim_snap_free(glim_snap *s);
int glim_snap_n(const glim_snap *s);
int glim_snap_write(const glim_snap *s, FILE *f);    // 0 when written
glim_snap *glim_snap_read(glim *m, FILE *f);         // NULL when it does not fit this model and context
