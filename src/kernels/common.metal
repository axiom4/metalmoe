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
template <typename TY> static inline void dq_bf16(device const uchar *row, uint c, uint h, threadgroup TY *y) {
    device const ushort *w = (device const ushort *)row + c * 32 + h * 16;
    for (int i = 0; i < 16; i++) y[i] = TY(as_type<float>(uint(w[i]) << 16));
}
template <typename TY> static inline void dq_f32(device const uchar *row, uint c, uint h, threadgroup TY *y) {
    device const float *w = (device const float *)row + c * 32 + h * 16;
    for (int i = 0; i < 16; i++) y[i] = TY(w[i]);
}
