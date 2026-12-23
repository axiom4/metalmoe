// Mistral 5 (GGUF architecture "nemochonk": NemoChonk Nano 95B-A7B, Flash 422B-A24B): three residual streams, layers of
// Gated DeltaProduct (recurrent) or multi-query attention with a sparse indexer (no positions), dense or latent-MoE FFNs.
// The router reads the streams before the layer's recurrent / attention block, so the experts it picks are read from the
// file into the expert cache while that block runs. Metal only (src/mistral5.m); llama.cpp is the reference
// (src/models/nemochonk.cpp, tests/mi5_logits_test.c).
#pragma once
#include "tokenizer.h"
#include "vit.h"
#include <stdint.h>
#include <stdio.h>

typedef struct mi5 mi5;

int mi5_is_model(const char *path);            // the GGUF's architecture is nemochonk
// weights mapped, Metal ready; NULL on error. mtp: the GGUF of the MTP head, for mi5_spec_next, or NULL; mmproj: that of the
// image encoder, or NULL
mi5 *mi5_load(const char *path, const char *mtp, const char *mmproj, int n_ctx);
void mi5_reset(mi5 *m);                        // back to an empty context
const tokenizer *mi5_tok(const mi5 *m);
int mi5_n_vocab(const mi5 *m);
int mi5_n_past(const mi5 *m);
// n tokens at mi5_n_past; logits of the last. NULL on error: after a failed GPU block the context is empty.
float *mi5_eval_gpu(mi5 *m, const int32_t *tok, int n);
// Speculative step with the MTP head: evaluates tok (chosen, not evaluated) and up to MI5_SPEC_MAX - 1 drafts after it in one
// block. Writes the 1 .. MI5_SPEC_MAX tokens that follow tok to out, all but the last evaluated, and returns their count, -1 on
// error: the samples metalmoe_sample gives with the same settings, up to rounding in near ties.
#define MI5_SPEC_MAX 4
int mi5_spec_next(mi5 *m, int32_t tok, float temp, float min_p, int top_k, float top_p, uint64_t seed, int32_t *out);
// The image encoder, NULL without one. A picture is ny rows of nx [IMG] tokens, [IMG_BREAK] between rows, [IMG_END] after the last.
vit *mi5_vit(const mi5 *m);
void mi5_prof_dump(void);                      // METALMOE_PROF=1: GPU time per stage since the last dump
void mi5_cache_stats(const mi5 *m, uint64_t *hits, uint64_t *loads, int *slots);   // expert picks, those read from the file

// Snapshots for a prompt cache. The recurrent states always; kv = 1: the K/V and indexer rows too, restorable after
// anything; kv = 0: restorable while the rows below it are untouched (rewinding the same conversation).
typedef struct mi5_snap mi5_snap;
mi5_snap *mi5_gpu_snap(mi5 *m, int kv);
int mi5_gpu_restore(mi5 *m, const mi5_snap *s);   // 0 when restored
void mi5_snap_free(mi5_snap *s);
int mi5_snap_n(const mi5_snap *s);
int mi5_snap_write(const mi5_snap *s, FILE *f);   // 0 when written
mi5_snap *mi5_snap_read(mi5 *m, FILE *f);         // NULL when it does not fit this model and context
