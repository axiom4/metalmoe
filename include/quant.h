// Dequantization and dot products for the GGML types the models use.
#pragma once
#include <stdint.h>
#include <stddef.h>

enum { T_F32 = 0, T_F16 = 1, T_Q8_0 = 8, T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ4_NL = 20, T_BF16 = 30, T_MXFP4 = 39, T_NVFP4 = 40 };

size_t row_bytes(uint32_t type, int64_t n);                  // bytes of one row of n elements
void   dequant_row(uint32_t type, const void *src, float *dst, int64_t n);
float  dot_row(uint32_t type, const void *row, const float *x, int64_t n);

// y[r] = dot(W row r, x) for r in [0, n_out); W rows of n_in elements, multithreaded.
void matvec(uint32_t type, const void *w, const float *x, float *y, int64_t n_in, int64_t n_out);
