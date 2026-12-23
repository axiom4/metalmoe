// Image encoders on the GPU, each read from its mmproj GGUF (src/vit.m): Mistral 5's (projector pixtral), Inkling 2's
// (inkling2v) and Muse Glimmer 1.5's (muse-glimmer-1.5). The engine of the language model loads it, and takes from it the
// embeddings of the image cells it evaluates. The reference is llama.cpp's mtmd (tests/vit_test.c).
#pragma once
#include <stdint.h>

typedef struct vit vit;
enum { VIT_MISTRAL5, VIT_INKLING2, VIT_GLIMMER };

// The cells (tokens) that a picture of w x h pixels takes: ny rows of nx. Inkling 2 and Muse Glimmer: at most
// METALMOE_IMG_MAX_TOKENS (default VIT_MAX_CELLS)
// shortcut: at 2048 Glimmer misses rows of 20-pixel text on a 4K screen, which it reads at 4096 in three times the time;
// raise it when the encoder is faster
#define VIT_MAX_CELLS 2048
void vit_size(int type, int w, int h, int *nx, int *ny);
// RGB8 rows [h][w][3] -> the cells' embeddings [ny * nx][n_embd], malloc'd (vit_add takes them); NULL on error
float *vit_encode(vit *v, const uint8_t *rgb, int w, int h, int *nx, int *ny);
// The next image cells evaluated take rows from .. to - 1 of embd, in the order added, instead of their token's embedding.
// Frees embd. 0, or -1: out of memory.
int vit_add(vit *v, float *embd, int from, int to);
void vit_clear(vit *v);   // drops the rows not evaluated: a stopped request must not hand them to the next one
