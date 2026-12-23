// Pictures for the image encoders (vit.h)
#pragma once
#include <stddef.h>
#include <stdint.h>

// Any format ImageIO reads (PNG, JPEG, GIF, WebP, HEIC ...) -> RGB8 rows [h][w][3], upright, malloc'd. NULL on failure.
uint8_t *vision_decode(const void *data, size_t len, int *w, int *h);
// RGB8 rows resized to ow x oh as Pillow does, bicubic or Lanczos; malloc'd
uint8_t *vision_resample(const uint8_t *rgb, int w, int h, int ow, int oh, int lanczos);
