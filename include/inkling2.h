// Inkling 2 (GGUF architecture "inkling2_loop", e.g. Inkling-2-Mini): CPU reference forward, one token at a time.
// Reference: llama.cpp src/models/inkling2.cpp and inkling2-loop.cpp (graph), llama-graph.cpp (MoE, attention bias).
#pragma once
#include "tokenizer.h"
#include <stdint.h>

typedef struct ink2 ink2;

ink2 *ink2_load(const char *path, int n_ctx);   // NULL on error
float *ink2_step(ink2 *m, int32_t token);       // logits [ink2_n_vocab], NULL when the context is full
void ink2_reset(ink2 *m);                       // back to an empty context
const tokenizer *ink2_tok(const ink2 *m);
int ink2_n_vocab(const ink2 *m);                // the unpadded vocabulary (the logits past it are dropped)
int ink2_n_past(const ink2 *m);
