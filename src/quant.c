#include "quant.h"
#include <dispatch/dispatch.h>
#include <math.h>
#include <string.h>

static inline float f16(const uint8_t *p) { _Float16 h; memcpy(&h, p, 2); return (float)h; }
static inline float bf16(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }

static const int8_t IQ4NL[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

size_t row_bytes(uint32_t t, int64_t n) {
    switch (t) {
    case T_F32: return n * 4;
    case T_F16: case T_BF16: return n * 2;
    case T_Q8_0: return n / 32 * 34;
    case T_IQ4_NL: return n / 32 * 18;
    case T_Q2_K: return n / 256 * 84;
    case T_Q3_K: return n / 256 * 110;
    case T_Q4_K: return n / 256 * 144;
    case T_Q5_K: return n / 256 * 176;
    case T_Q6_K: return n / 256 * 210;
    case T_MXFP4: return n / 32 * 17;
    case T_NVFP4: return n / 64 * 36;
    }
    return 0;
}

// NVFP4 scale: unsigned E4M3, halved because the E2M1 table below is doubled (as in ggml)
static inline float ue4m3(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0;
    int e = (x >> 3) & 15, m = x & 7;
    return (e ? ldexpf(1.0f + m / 8.0f, e - 7) : ldexpf((float)m, -9)) * 0.5f;
}
static const int8_t FP4[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

static inline void scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

void dequant_row(uint32_t t, const void *src, float *y, int64_t n) {
    const uint8_t *p = src;
    switch (t) {
    case T_F32: memcpy(y, p, n * 4); return;
    case T_F16: for (int64_t i = 0; i < n; i++) y[i] = f16(p + 2 * i); return;
    case T_BF16: for (int64_t i = 0; i < n; i++) { uint16_t v; memcpy(&v, p + 2 * i, 2); y[i] = bf16(v); } return;
    case T_Q8_0:
        for (int64_t b = 0; b < n / 32; b++, p += 34) {
            float d = f16(p); const int8_t *q = (const int8_t *)(p + 2);
            for (int j = 0; j < 32; j++) *y++ = d * q[j];
        }
        return;
    case T_MXFP4:   // 32 values: a power-of-two scale (E8M0, halved: the table is doubled), then 16 bytes of E2M1 pairs (j, j + 16)
        for (int64_t b = 0; b < n / 32; b++, p += 17, y += 32) {
            float d = ldexpf(1.0f, p[0] - 128);
            for (int j = 0; j < 16; j++) { y[j] = d * FP4[p[1 + j] & 15]; y[j + 16] = d * FP4[p[1 + j] >> 4]; }
        }
        return;
    case T_NVFP4:   // 64 values: 4 E4M3 scales (one per 16), then 32 bytes of E2M1 pairs (j, j + 8) per 16
        for (int64_t b = 0; b < n / 64; b++, p += 36) {
            for (int s = 0; s < 4; s++, y += 16) {
                float d = ue4m3(p[s]); const uint8_t *q = p + 4 + 8 * s;
                for (int j = 0; j < 8; j++) { y[j] = d * FP4[q[j] & 15]; y[j + 8] = d * FP4[q[j] >> 4]; }
            }
        }
        return;
    case T_IQ4_NL:
        for (int64_t b = 0; b < n / 32; b++, p += 18) {
            float d = f16(p); const uint8_t *q = p + 2;
            for (int j = 0; j < 16; j++) { y[j] = d * IQ4NL[q[j] & 15]; y[j + 16] = d * IQ4NL[q[j] >> 4]; }
            y += 32;
        }
        return;
    case T_Q4_K:
        for (int64_t b = 0; b < n / 256; b++, p += 144) {
            float d = f16(p), dmin = f16(p + 2);
            const uint8_t *sc = p + 4, *q = p + 16;
            for (int j = 0, is = 0; j < 256; j += 64, is += 2, q += 32) {
                uint8_t s1, m1, s2, m2;
                scale_min_k4(is, sc, &s1, &m1); scale_min_k4(is + 1, sc, &s2, &m2);
                float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
                for (int l = 0; l < 32; l++) y[l] = d1 * (q[l] & 15) - mm1;
                for (int l = 0; l < 32; l++) y[32 + l] = d2 * (q[l] >> 4) - mm2;
                y += 64;
            }
        }
        return;
    case T_Q5_K:   // d, dmin, 12 scale bytes as q4_K, qh[32] (bit 2j / 2j+1: the 5th bit of 64-group j), qs[128]
        for (int64_t b = 0; b < n / 256; b++, p += 176) {
            float d = f16(p), dmin = f16(p + 2);
            const uint8_t *sc = p + 4, *qh = p + 16, *q = p + 48;
            for (int j = 0, is = 0; j < 4; j++, is += 2, q += 32) {
                uint8_t s1, m1, s2, m2;
                scale_min_k4(is, sc, &s1, &m1); scale_min_k4(is + 1, sc, &s2, &m2);
                float d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2;
                for (int l = 0; l < 32; l++) y[l] = d1 * ((q[l] & 15) + (qh[l] >> 2 * j & 1) * 16) - mm1;
                for (int l = 0; l < 32; l++) y[32 + l] = d2 * ((q[l] >> 4) + (qh[l] >> (2 * j + 1) & 1) * 16) - mm2;
                y += 64;
            }
        }
        return;
    case T_Q6_K:   // ql[128], qh[64], int8 scales[16] (one per 16 values), d
        for (int64_t b = 0; b < n / 256; b++, p += 210) {
            const uint8_t *ql = p, *qh = p + 128; const int8_t *sc = (const int8_t *)(p + 192);
            float d = f16(p + 208);
            for (int h = 0; h < 2; h++, ql += 64, qh += 32, sc += 8, y += 128)
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    y[l]      = d * sc[is]     * (((ql[l] & 15)      | (qh[l] & 3) << 4)      - 32);
                    y[l + 32] = d * sc[is + 2] * (((ql[l + 32] & 15) | (qh[l] >> 2 & 3) << 4) - 32);
                    y[l + 64] = d * sc[is + 4] * (((ql[l] >> 4)      | (qh[l] >> 4 & 3) << 4) - 32);
                    y[l + 96] = d * sc[is + 6] * (((ql[l + 32] >> 4) | (qh[l] >> 6 & 3) << 4) - 32);
                }
        }
        return;
    case T_Q2_K:   // scales[16] (low nibble scale, high nibble min, per 16 values), qs[64] 2-bit, d, dmin
        for (int64_t b = 0; b < n / 256; b++, p += 84) {
            float d = f16(p + 80), dm = f16(p + 82);
            for (int i = 0; i < 256; i++) {   // value i: byte (i / 128) * 32 + i % 32, bits 2 * ((i / 32) % 4), scale i / 16
                uint8_t sc = p[i / 16], q = (p[16 + i / 128 * 32 + i % 32] >> 2 * (i / 32 % 4)) & 3;
                *y++ = d * (sc & 15) * q - dm * (sc >> 4);
            }
        }
        return;
    case T_Q3_K:   // hmask[32] (the 3rd bit, inverted: set = no -4), qs[64] 2-bit, 12 bytes of 16 6-bit scales, d
        for (int64_t b = 0; b < n / 256; b++, p += 110) {
            const uint8_t *hm = p, *q = p + 32, *s = p + 96;
            float d = f16(p + 108);
            int8_t sc[16];
            for (int i = 0; i < 16; i++)   // low 4 bits: s[i % 8] nibble i / 8; high 2 bits: s[8 + i % 4] bits 2 (i / 4)
                sc[i] = (int8_t)(((s[i % 8] >> 4 * (i / 8)) & 15) | ((s[8 + i % 4] >> 2 * (i / 4)) & 3) << 4) - 32;
            for (int h = 0, is = 0; h < 2; h++, q += 32)
                for (int sh = 0; sh < 4; sh++) {
                    uint8_t mk = 1 << (4 * h + sh);
                    for (int half = 0; half < 2; half++, is++)
                        for (int l = 0; l < 16; l++) {
                            int i = half * 16 + l;
                            *y++ = d * sc[is] * (((q[i] >> 2 * sh) & 3) - (hm[i] & mk ? 0 : 4));
                        }
                }
        }
        return;
    }
}

float dot_row(uint32_t t, const void *row, const float *x, int64_t n) {
    const uint8_t *p = row;
    float s = 0;
    switch (t) {
    case T_F32: { const float *w = row; for (int64_t i = 0; i < n; i++) s += w[i] * x[i]; return s; }
    case T_Q8_0:
        for (int64_t b = 0; b < n / 32; b++, p += 34, x += 32) {
            const int8_t *q = (const int8_t *)(p + 2); float a = 0;
            for (int j = 0; j < 32; j++) a += q[j] * x[j];
            s += f16(p) * a;
        }
        return s;
    case T_Q4_K:
        for (int64_t b = 0; b < n / 256; b++, p += 144) {
            float d = f16(p), dmin = f16(p + 2);
            const uint8_t *sc = p + 4, *q = p + 16;
            for (int is = 0; is < 8; is += 2, q += 32, x += 64) {
                uint8_t s1, m1, s2, m2;
                scale_min_k4(is, sc, &s1, &m1); scale_min_k4(is + 1, sc, &s2, &m2);
                float a1 = 0, a2 = 0, x1 = 0, x2 = 0;
                for (int l = 0; l < 32; l++) { a1 += (q[l] & 15) * x[l]; x1 += x[l]; a2 += (q[l] >> 4) * x[32 + l]; x2 += x[32 + l]; }
                s += d * (s1 * a1 + s2 * a2) - dmin * (m1 * x1 + m2 * x2);
            }
        }
        return s;
    default: {
        float tmp[256];   // f16 / bf16 / iq4_nl / mxfp4 / nvfp4 / q2_K-q6_K: dequant in 256-element chunks (rows are whole blocks)
        for (int64_t i = 0; i < n; i += 256) {
            int64_t c = n - i < 256 ? n - i : 256;
            dequant_row(t, p + row_bytes(t, i), tmp, c);
            for (int64_t j = 0; j < c; j++) s += tmp[j] * x[i + j];
        }
        return s;
    }
    }
}

void matvec(uint32_t t, const void *w, const float *x, float *y, int64_t n_in, int64_t n_out) {
    size_t rb = row_bytes(t, n_in);
    const int64_t chunk = 64;
    int64_t nchunks = (n_out + chunk - 1) / chunk;
    if (nchunks == 1) { for (int64_t r = 0; r < n_out; r++) y[r] = dot_row(t, (const uint8_t *)w + r * rb, x, n_in); return; }
    dispatch_apply(nchunks, DISPATCH_APPLY_AUTO, ^(size_t c) {
        int64_t r1 = (int64_t)(c + 1) * chunk < n_out ? (int64_t)(c + 1) * chunk : n_out;
        for (int64_t r = (int64_t)c * chunk; r < r1; r++) y[r] = dot_row(t, (const uint8_t *)w + r * rb, x, n_in);
    });
}
