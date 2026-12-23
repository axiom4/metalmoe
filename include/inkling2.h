// Inkling 2 (GGUF architecture "inkling2_loop", e.g. Inkling-2-Mini): CPU reference forward, one token at a time,
// and the Metal path (inkling2_metal.m), blocks of tokens.
// Reference: llama.cpp src/models/inkling2.cpp and inkling2-loop.cpp (graph), llama-graph.cpp (MoE, attention bias).
#pragma once
#include "tokenizer.h"
#include "vit.h"
#include <stdint.h>
#include <stdio.h>

typedef struct ink2 ink2;

ink2 *ink2_load(const char *path, int n_ctx);   // NULL on error
float *ink2_step(ink2 *m, int32_t token);       // logits [ink2_n_vocab], NULL when the context is full
void ink2_reset(ink2 *m);                       // back to an empty context
const tokenizer *ink2_tok(const ink2 *m);
int ink2_n_vocab(const ink2 *m);                // the unpadded vocabulary (the logits past it are dropped)
int ink2_n_past(const ink2 *m);

// Metal. After ink2_gpu_init, use ink2_eval_gpu instead of ink2_step (one model, one path; ink2_reset for both).
int ink2_gpu_init(ink2 *m, const char *mmproj);            // 0 when ready; mmproj: the GGUF of the image encoder, or NULL
vit *ink2_vit(const ink2 *m);                              // the encoder, NULL without one; its cells are <|unused_200054|> tokens
float *ink2_eval_gpu(ink2 *m, const int32_t *tok, int n);  // n tokens at ink2_n_past; logits of the last, NULL on error
void ink2_prof_dump(void);                                 // METALMOE_PROF=1: GPU time per stage since the last dump
uint64_t ink2_weights_key(const ink2 *m);                  // 0, or a hash of the METALMOE_ABLATE edit

// GPU state snapshots for a prompt cache. kv = 0: restorable only while positions below it are untouched (rewinding
// the same conversation); kv = 1: also the full-attention K/V rows, restorable after anything.
typedef struct ink2_snap ink2_snap;
ink2_snap *ink2_gpu_snap(ink2 *m, int kv);           // NULL on error or an empty context
int ink2_gpu_restore(ink2 *m, const ink2_snap *s);   // 0 when restored
void ink2_snap_free(ink2_snap *s);
int ink2_snap_n(const ink2_snap *s);                 // positions
int ink2_snap_write(const ink2_snap *s, FILE *f);    // 0 when written
ink2_snap *ink2_snap_read(ink2 *m, FILE *f);         // NULL when it does not fit this model and context
