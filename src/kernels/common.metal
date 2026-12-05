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
// dot of chunk c of a row with x[0..32)
static inline float chunk_q8_0(device const uchar *row, uint c, device const float *x) {
    device const uchar *b = row + c * 34;
    float d = float(*(device const half *)b);
    device const char *q = (device const char *)(b + 2);
    float a = 0;
    for (int j = 0; j < 32; j += 4) a += dot(float4(*(device const packed_char4 *)(q + j)), *(device const float4 *)(x + j));
    return d * a;
}
static inline void q4k_scale(device const uchar *b, uint is, thread float &ds, thread float &dm) {
    device const uchar *sc = b + 4;
    uchar s, m;
    if (is < 4) { s = sc[is] & 63; m = sc[is + 4] & 63; }
    else { s = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4); m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
    ds = float(*(device const half *)b) * s; dm = float(*(device const half *)(b + 2)) * m;
}
static inline float chunk_q4_K(device const uchar *row, uint c, device const float *x) {
    device const uchar *b = row + (c >> 3) * 144;
    uint j = c & 7;                                   // chunk j of the superblock: 64-group j/2, nibble j&1, scale j
    float ds, dm; q4k_scale(b, j, ds, dm);
    device const uchar *q = b + 16 + (j >> 1) * 32;
    float a = 0, xs = 0;
    for (int l = 0; l < 32; l += 4) {
        uchar4 qq = *(device const packed_uchar4 *)(q + l);
        float4 xx = *(device const float4 *)(x + l);
        a += dot((j & 1) ? float4(qq >> 4) : float4(qq & 15), xx); xs += xx.x + xx.y + xx.z + xx.w;
    }
    return ds * a - dm * xs;
}
static inline float chunk_bf16(device const uchar *row, uint c, device const float *x) {
    device const ushort *w = (device const ushort *)row + c * 32;
    float a = 0;
    for (int j = 0; j < 32; j++) a += as_type<float>(uint(w[j]) << 16) * x[j];
    return a;
}
static inline float chunk_f32(device const uchar *row, uint c, device const float *x) {
    device const float4 *w = (device const float4 *)((device const float *)row + c * 32);
    float a = 0;
    for (int j = 0; j < 8; j++) a += dot(w[j], *(device const float4 *)(x + 4 * j));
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
template <typename TY> static inline void dq_bf16(device const uchar *row, uint c, uint h, threadgroup TY *y) {
    device const ushort *w = (device const ushort *)row + c * 32 + h * 16;
    for (int i = 0; i < 16; i++) y[i] = TY(as_type<float>(uint(w[i]) << 16));
}
template <typename TY> static inline void dq_f32(device const uchar *row, uint c, uint h, threadgroup TY *y) {
    device const float *w = (device const float *)row + c * 32 + h * 16;
    for (int i = 0; i < 16; i++) y[i] = TY(w[i]);
}
