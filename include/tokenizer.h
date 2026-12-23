// Byte-level BPE tokenizer (pre-tokenizer: Qwen 3.5/4, GPT-4o for tokenizer.ggml.pre "inkling2", Tekken for "tekken-num3"), loaded from GGUF metadata.
#pragma once
#include "gguf.h"
#include <stdint.h>

typedef struct tokenizer tokenizer;

tokenizer *tok_load(const gguf *g);
// Tokenize `text`. parse_special: recognise control tokens like <|im_start|>. Returns count, or -needed if cap too small.
int tok_encode(const tokenizer *t, const char *text, int len, int32_t *out, int cap, int parse_special);
// Bytes of a token (byte-level decoded). Returns length written (no NUL).
int tok_piece(const tokenizer *t, int32_t id, char *buf, int cap);
int tok_n_vocab(const tokenizer *t);
int tok_is_eog(const tokenizer *t, int32_t id);
int tok_is_control(const tokenizer *t, int32_t id);   // like <|im_start|>: recognised only with parse_special
int32_t tok_find(const tokenizer *t, const char *s);  // exact token string lookup (mapped form), -1 if absent
