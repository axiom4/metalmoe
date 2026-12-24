// FLUX.2 [klein] 4B: pictures from a description, and changes to pictures. Three files: the transformer (GGUF), its text
// encoder Qwen3-4B (GGUF) and the autoencoder (safetensors, diffusers' names). A transformer that is a .safetensors file
// is FLUX 3 Image Klein: its Qwen3-VL text encoder is read from text_encoder/ beside it, the Qwen3 file gives the tokenizer.
#pragma once
#include <stdint.h>

typedef struct flux2 flux2;
enum { FLUX2_REFS = 4, FLUX2_STEPS = 50, FLUX2_TXT = 512 };
typedef struct { const uint8_t *rgb; int w, h; } flux2_pic;   // rows of RGB8
typedef struct {
    const char *prompt;
    int w, h;                    // multiples of 16
    int steps;                   // 0: what the model was distilled for (4; FLUX 3: 16)
    uint64_t seed;
    flux2_pic ref[FLUX2_REFS]; int n_ref;   // pictures to change or to take from; sides multiples of 16
    const uint8_t *mask;         // w * h, NULL: all; 0 keeps ref[0] (then of size w x h) in the latents, so nearly: the caller puts its pixels back
    // before each stage: "text", "read", "load", "step" (i of n), "draw"; not 0: stop
    int (*progress)(void *u, const char *stage, int i, int n); void *user;
} flux2_job;

flux2 *flux2_load(const char *dit, const char *enc, const char *vae);   // NULL: printed on stderr
uint8_t *flux2_run(flux2 *f, const flux2_job *j, char *err, int nerr);  // w * h * 3, malloc'd; NULL: err ("stopped" when progress said so)
// for the tests
void flux2_schedule(int steps, int tokens, float *t);                   // steps + 1 times, 1 to 0
int flux2_debug_text(flux2 *f, const char *prompt, float *out);         // FLUX2_TXT x 7680
int flux2_debug_dit(flux2 *f, const float *x, int h, int w, const float *txt, float t, float *out);   // h * w x 128 (h, w in tokens)
int flux2_debug_vae(flux2 *f, const float *z, int h, int w, float *rgb);     // 32 x h x w -> 3 x 8h x 8w
int flux2_debug_encode(flux2 *f, const float *rgb, int h, int w, float *z);  // 3 x h x w -> h/16 * w/16 x 128, normalised
