// Metal kernels for Qwen4-35B-A3B, one file per topic (see KERNELS in the Makefile). Every kernel works on a block of
// T tokens (decode is T = 1). This file: shared helpers, threadgroup reductions, activations, quantized-row readers.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define TG 256

// ---------------------------------------------------------------- reductions
static inline float tg_sum(float v, threadgroup float *sh, uint tid, uint nt) {
    v = simd_sum(v);
    if ((tid & 31) == 0) sh[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0;
    for (uint i = 0; i < (nt + 31) / 32; i++) r += sh[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}
static inline float tg_max(float v, threadgroup float *sh, uint tid, uint nt) {
    v = simd_max(v);
    if ((tid & 31) == 0) sh[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = -INFINITY;
    for (uint i = 0; i < (nt + 31) / 32; i++) r = max(r, sh[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}
static inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float silu(float x) { return x * sigm(x); }

// ---------------------------------------------------------------- quantized 32-element chunks
// chunk c of a row, dequantized into registers: the matvec dots it with every token of the block, so the bytes are
// converted once (re-reading them per token made the kernel instruction-bound: 2 tokens cost 2.1x, now ~1x)
static inline void chunk_q8_0(device const uchar *row, uint c, thread float4 *w) {
    device const uchar *b = row + c * 34;
    float d = float(*(device const half *)b);
    device const char *q = (device const char *)(b + 2);
    for (int j = 0; j < 8; j++) w[j] = d * float4(*(device const packed_char4 *)(q + 4 * j));
}
static inline void q4k_scale(device const uchar *b, uint is, thread float &ds, thread float &dm) {
    device const uchar *sc = b + 4;
    uchar s, m;
    if (is < 4) { s = sc[is] & 63; m = sc[is + 4] & 63; }
    else { s = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4); m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
    ds = float(*(device const half *)b) * s; dm = float(*(device const half *)(b + 2)) * m;
}
static inline void chunk_q4_K(device const uchar *row, uint c, thread float4 *w) {
    device const uchar *b = row + (c >> 3) * 144;
    uint j = c & 7;                                   // chunk j of the superblock: 64-group j/2, nibble j&1, scale j
    float ds, dm; q4k_scale(b, j, ds, dm);
    device const uchar *q = b + 16 + (j >> 1) * 32;
    for (int l = 0; l < 8; l++) {
        uchar4 qq = *(device const packed_uchar4 *)(q + 4 * l);
        w[l] = ds * ((j & 1) ? float4(qq >> 4) : float4(qq & 15)) - dm;
    }
}
// q5_K: q4_K plus a 5th bit per value, qh bit j for chunk j
static inline void chunk_q5_K(device const uchar *row, uint c, thread float4 *w) {
    device const uchar *b = row + (c >> 3) * 176;
    uint j = c & 7;
    float ds, dm; q4k_scale(b, j, ds, dm);
    device const uchar *q = b + 48 + (j >> 1) * 32, *qh = b + 16;
    for (int l = 0; l < 8; l++) {
        uchar4 qq = *(device const packed_uchar4 *)(q + 4 * l), hh = *(device const packed_uchar4 *)(qh + 4 * l);
        w[l] = ds * (float4((j & 1) ? (qq >> 4) : (qq & 15)) + 16.0f * float4((hh >> uchar(j)) & 1)) - dm;
    }
}
// q6_K: chunk j = 128-half j / 4, quarter j % 4 (ql low / high nibbles of bytes 0-31 / 32-63, qh bits 2 (j % 4)),
// two int8 scales of 16 values each
struct q6k { device const uchar *ql, *qh; float d0, d1; uchar s1, s2; };
static inline q6k q6k_at(device const uchar *b, uint j) {
    uint h = j >> 2, qq = j & 3;
    device const char *sc = (device const char *)(b + 192) + h * 8 + qq * 2;
    float d = float(*(device const half *)(b + 208));
    return { b + h * 64 + (qq & 1) * 32, b + 128 + h * 32, d * sc[0], d * sc[1], uchar((qq >> 1) * 4), uchar(2 * qq) };
}
static inline void chunk_q6_K(device const uchar *row, uint c, thread float4 *w) {
    q6k k = q6k_at(row + (c >> 3) * 210, c & 7);
    for (int l = 0; l < 8; l++) {
        uchar4 lo = (*(device const packed_uchar4 *)(k.ql + 4 * l) >> k.s1) & 15, hi = (*(device const packed_uchar4 *)(k.qh + 4 * l) >> k.s2) & 3;
        w[l] = (l < 4 ? k.d0 : k.d1) * (float4(lo | (hi << 4)) - 32.0f);
    }
}
// q3_K: scale i of 16 (6 bits: a nibble of bytes 0-7, 2 bits of bytes 8-11), as in dequant_row
static inline float q3k_scale(device const uchar *b, uint i) {
    device const uchar *s = b + 96;
    int v = ((s[i % 8] >> (4 * (i / 8))) & 15) | (((s[8 + i % 4] >> (2 * (i / 4))) & 3) << 4);
    return float(*(device const half *)(b + 108)) * float(v - 32);
}
// chunk j = 128-half j / 4, 2-bit plane j % 4 of qs; hmask bit 4 (j / 4) + j % 4 clear: minus 4
static inline void chunk_q3_K(device const uchar *row, uint c, thread float4 *w) {
    device const uchar *b = row + (c >> 3) * 110;
    uint j = c & 7, h = j >> 2, sh = j & 3;
    device const uchar *q = b + 32 + h * 32;
    float d0 = q3k_scale(b, h * 8 + sh * 2), d1 = q3k_scale(b, h * 8 + sh * 2 + 1);
    uchar m = 4 * h + sh;
    for (int l = 0; l < 8; l++) {
        uchar4 qq = (*(device const packed_uchar4 *)(q + 4 * l) >> uchar(2 * sh)) & 3, hm = (*(device const packed_uchar4 *)(b + 4 * l) >> m) & 1;
        w[l] = (l < 4 ? d0 : d1) * (float4(qq) - 4.0f + 4.0f * float4(hm));
    }
}
// q2_K: 84-byte blocks of 256: 16 scale bytes (low nibble scale, high nibble min, per 16 values), 64 bytes of 2-bit
// values (value i: byte (i / 128) * 32 + i % 32, bits 2 * ((i / 32) % 4)), half d, half dmin
static inline void chunk_q2_K(device const uchar *row, uint c, thread float4 *w) {
    device const uchar *b = row + (c >> 3) * 84;
    uint j = c & 7, sh = j & 3;
    device const uchar *q = b + 16 + (j >> 2) * 32;
    float d = float(*(device const half *)(b + 80)), dm = float(*(device const half *)(b + 82));
    uchar s0 = b[2 * j], s1 = b[2 * j + 1];
    float d0 = d * (s0 & 15), m0 = dm * (s0 >> 4), d1 = d * (s1 & 15), m1 = dm * (s1 >> 4);
    for (int l = 0; l < 8; l++) {
        float4 qq = float4((*(device const packed_uchar4 *)(q + 4 * l) >> uchar(2 * sh)) & 3);
        w[l] = l < 4 ? d0 * qq - m0 : d1 * qq - m1;
    }
}
static inline void chunk_bf16(device const uchar *row, uint c, thread float4 *w) {
    device const ushort4 *v = (device const ushort4 *)((device const ushort *)row + c * 32);
    for (int j = 0; j < 8; j++) w[j] = as_type<float4>(uint4(v[j]) << 16);
}
static inline void chunk_f32(device const uchar *row, uint c, thread float4 *w) {
    device const float4 *v = (device const float4 *)((device const float *)row + c * 32);
    for (int j = 0; j < 8; j++) w[j] = v[j];
}
static inline float dot32(thread const float4 *w, device const float *x) {
    device const float4 *x4 = (device const float4 *)x;
    float a = 0;
    for (int j = 0; j < 8; j++) a += dot(w[j], x4[j]);
    return a;
}
// dequantize values [h*16, h*16+16) of chunk c into y
template <typename TY> static inline void dq_q8_0(device const uchar *row, uint c, uint h, threadgroup TY *y) {
    device const uchar *b = row + c * 34;
    float d = float(*(device const half *)b);
    device const char *q = (device const char *)(b + 2) + h * 16;
    for (int i = 0; i < 16; i++) y[i] = TY(d * q[i]);
}
template <typename TY> static inline void dq_q4_K(device const uchar *row, uint c, uint h, threadgroup TY *y) {
    device const uchar *b = row + (c >> 3) * 144;
    uint j = c & 7;
    float ds, dm; q4k_scale(b, j, ds, dm);
    device const uchar *q = b + 16 + (j >> 1) * 32 + h * 16;
    for (int i = 0; i < 16; i++) y[i] = TY(ds * ((j & 1) ? (q[i] >> 4) : (q[i] & 15)) - dm);
}
template <typename TY> static inline void dq_q5_K(device const uchar *row, uint c, uint h, threadgroup TY *y) {
    device const uchar *b = row + (c >> 3) * 176;
    uint j = c & 7;
    float ds, dm; q4k_scale(b, j, ds, dm);
    device const uchar *q = b + 48 + (j >> 1) * 32 + h * 16, *qh = b + 16 + h * 16;
    for (int i = 0; i < 16; i++) y[i] = TY(ds * (((j & 1) ? (q[i] >> 4) : (q[i] & 15)) + 16 * ((qh[i] >> j) & 1)) - dm);
}
template <typename TY> static inline void dq_q6_K(device const uchar *row, uint c, uint h, threadgroup TY *y) {
    q6k k = q6k_at(row + (c >> 3) * 210, c & 7);
    float d = h ? k.d1 : k.d0; device const uchar *ql = k.ql + h * 16, *qh = k.qh + h * 16;
    for (int i = 0; i < 16; i++) y[i] = TY(d * (float(((ql[i] >> k.s1) & 15) | (((qh[i] >> k.s2) & 3) << 4)) - 32.0f));
}
template <typename TY> static inline void dq_q3_K(device const uchar *row, uint c, uint h, threadgroup TY *y) {
    device const uchar *b = row + (c >> 3) * 110;
    uint j = c & 7, hb = j >> 2, sh = j & 3;
    device const uchar *q = b + 32 + hb * 32 + h * 16, *hm = b + h * 16;
    float d = q3k_scale(b, hb * 8 + sh * 2 + h);
    uint m = 4 * hb + sh;
    for (int i = 0; i < 16; i++) y[i] = TY(d * (float((q[i] >> (2 * sh)) & 3) - ((hm[i] >> m) & 1 ? 0.0f : 4.0f)));
}
template <typename TY> static inline void dq_q2_K(device const uchar *row, uint c, uint h, threadgroup TY *y) {
    device const uchar *b = row + (c >> 3) * 84;
    uint j = c & 7, sh = j & 3;
    device const uchar *q = b + 16 + (j >> 2) * 32 + h * 16;
    uchar s = b[2 * j + h];
    float d = float(*(device const half *)(b + 80)) * (s & 15), m = float(*(device const half *)(b + 82)) * (s >> 4);
    for (int i = 0; i < 16; i++) y[i] = TY(d * float((q[i] >> (2 * sh)) & 3) - m);
}
template <typename TY> static inline void dq_bf16(device const uchar *row, uint c, uint h, threadgroup TY *y) {
    device const ushort *w = (device const ushort *)row + c * 32 + h * 16;
    for (int i = 0; i < 16; i++) y[i] = TY(as_type<float>(uint(w[i]) << 16));
}
template <typename TY> static inline void dq_f32(device const uchar *row, uint c, uint h, threadgroup TY *y) {
    device const float *w = (device const float *)row + c * 32 + h * 16;
    for (int i = 0; i < 16; i++) y[i] = TY(w[i]);
}
// nvfp4: blocks of 64 values, 36 bytes: 4 unsigned E4M3 scales (one per 16 values), then per 16 values 8 bytes of
// E2M1 pairs (value j low nibble, value j + 8 high). The table is doubled and the scale halved, as in ggml.
constant float FP4_T[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
static inline float ue4m3(uchar x) {
    if (x == 0 || x == 0x7F) return 0;
    int e = (x >> 3) & 15, m = x & 7;
    return (e ? ldexp(1.0f + m / 8.0f, e - 7) : ldexp((float)m, -9)) * 0.5f;
}
// E2M1 nibbles of bytes 0 and 2 of u (bits 0-3, 16-19) as half: sign to bit 15, exponent and mantissa to bits 9-11,
// so a half holds the doubled table value times 2^-15 (subnormal 0.5 included)
static inline half2 e2m1_h2(uint u) { return as_type<half2>(((u & 0x00070007u) << 9) | ((u & 0x00080008u) << 12)); }
// low nibbles of the 4 bytes of x, in byte order
static inline float4 e2m1_lo4(uint x) {
    return float4(float2(e2m1_h2((x & 0xFu) | ((x >> 8 & 0xFu) << 16))), float2(e2m1_h2((x >> 16 & 0xFu) | ((x >> 24 & 0xFu) << 16))));
}
static inline void chunk_nvfp4(device const uchar *row, uint c, thread float4 *w) {
    device const uchar *b = row + (c >> 1) * 36;   // 36-byte blocks: 4-byte aligned
    uint sc = *(device const uint *)b;
    for (uint k = 0; k < 2; k++) {
        uint s = (c & 1) * 2 + k;
        float d = ue4m3(sc >> (8 * s) & 0xFF) * 32768.0f;
        device const uint *q = (device const uint *)(b + 4 + 8 * s);
        uint q0 = q[0], q1 = q[1];
        w[4 * k] = e2m1_lo4(q0) * d; w[4 * k + 1] = e2m1_lo4(q1) * d;
        w[4 * k + 2] = e2m1_lo4(q0 >> 4) * d; w[4 * k + 3] = e2m1_lo4(q1 >> 4) * d;
    }
}
template <typename TY> static inline void dq_nvfp4(device const uchar *row, uint c, uint h, threadgroup TY *y) {
    device const uchar *b = row + (c >> 1) * 36;
    uint s = (c & 1) * 2 + h;
    float d = ue4m3(b[s]); device const uchar *q = b + 4 + 8 * s;
    for (int j = 0; j < 8; j++) { y[j] = TY(d * FP4_T[q[j] & 15]); y[j + 8] = TY(d * FP4_T[q[j] >> 4]); }
}
// mxfp4: blocks of 32 values, 17 bytes: the scale's exponent (E8M0, halved as in ggml: 2^(e - 128)), then 16 bytes of
// E2M1 pairs (value j low nibble, value j + 16 high)
static inline void chunk_mxfp4(device const uchar *row, uint c, thread float4 *w) {
    device const uchar *b = row + c * 17;
    float d = ldexp(1.0f, int(b[0]) - 113);   // * 2^15, the scale of e2m1_h2
    for (int j = 0; j < 4; j++) {
        uint q = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b + 1 + 4 * j)));   // unaligned: read as bytes
        w[j] = e2m1_lo4(q) * d; w[4 + j] = e2m1_lo4(q >> 4) * d;
    }
}
template <typename TY> static inline void dq_mxfp4(device const uchar *row, uint c, uint h, threadgroup TY *y) {
    device const uchar *b = row + c * 17;
    float d = ldexp(1.0f, int(b[0]) - 128);
    for (int j = 0; j < 16; j++) y[j] = TY(d * FP4_T[(b[1 + j] >> (4 * h)) & 15]);
}
// Interleaved M-RoPE (rope sections 11/11/10 over 32 pairs): pair i turns by the cell's t (i % 3 == 0), h (1) or w (2)
// position; mp[cell] = (t, h, w, 0). Text cells have t = h = w: plain rope at t.
static inline float mrope_pos(device const uint4 *mp, uint cell, uint i) {
    uint4 q = mp[cell];
    return float(i % 3 == 1 ? q.y : i % 3 == 2 ? q.z : q.x);
}
