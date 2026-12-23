// Pictures for the image encoders, and that of Qwen4 (the mmproj GGUF: Qwen3-VL style ViT, projector qwen3vl_merger), on the
// CPU with Accelerate. The other models': vit.h.
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct vision vision;

vision *vision_load(const char *mmproj_path);   // NULL on failure (message on stderr)
// Any format ImageIO reads (PNG, JPEG, GIF, WebP, HEIC ...) -> RGB8 rows [h][w][3], upright, malloc'd. NULL on failure.
uint8_t *vision_decode(const void *data, size_t len, int *w, int *h);
// RGB8 rows resized to ow x oh as Pillow does, bicubic or Lanczos; malloc'd
uint8_t *vision_resample(const uint8_t *rgb, int w, int h, int ow, int oh, int lanczos);
// Size the encoder takes the image at: sides multiples of 32, aspect kept, between METALMOE_IMG_MIN_TOKENS (8) and
// METALMOE_IMG_MAX_TOKENS (1024) tokens of 32x32 pixels.
void vision_size(int w, int h, int *rw, int *rh);
// RGB8 image -> embeddings [nx * ny][n_embd of the language model], row-major over the token grid nx x ny (malloc'd;
// metalmoe_add_image takes them). NULL on failure.
float *vision_encode(vision *v, const uint8_t *rgb, int w, int h, int *nx, int *ny);
