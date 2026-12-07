// Quantized weight types: rows quantized by ggml, then dequant_row vs ggml's to_float (exact), and the Metal matmuls
// (mv: matvec, mm: simdgroup tiles, mh64 / mh128: tensor tiles on half activations) vs a double reference.
// No model needed. usage: quant_test
#import <Metal/Metal.h>
#include "gpu_params.h"
#include "kernels_src.h"
#include "quant.h"
#include <ggml.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N_OUT = 96, T_MV = 3, T_MM = 40 };
static int N_IN;   // 512 (16 lanes per matvec row, as the expert down projection) and 2048

static id<MTLDevice> dev;
static uint32_t rng = 12345;
static float frand(void) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) / 16777216.0f * 2 - 1; }

static id<MTLComputePipelineState> mkpipe(id<MTLLibrary> lib, const char *name) {
    NSError *err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
    if (!p) { fprintf(stderr, "pipeline %s missing\n", name); exit(1); }
    return p;
}

// max |gpu - ref| / max |ref| over T x N_OUT outputs
static double run(id<MTLLibrary> lib, const char *kname, id<MTLBuffer> W, size_t rb, int T, const float *x, const double *ref) {
    id<MTLCommandQueue> cq = [dev newCommandQueue];
    id<MTLBuffer> A = [dev newBufferWithLength:(size_t)T * (N_IN + N_OUT) * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> I = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> X = [dev newBufferWithLength:(size_t)T * N_IN * 2 options:MTLResourceStorageModeShared];
    float *a = A.contents; __fp16 *xh = X.contents;
    memcpy(a, x, (size_t)T * N_IN * 4);
    for (int i = 0; i < T * N_IN; i++) xh[i] = x[i];
    uint32_t y = T * N_IN;
    id<MTLCommandBuffer> cb = [cq commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:mkpipe(lib, kname)];
    [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:A offset:0 atIndex:1]; [e setBuffer:I offset:0 atIndex:2];
    if (!strncmp(kname, "mv_", 3)) {
        uint32_t L = N_IN / 32 < 32 ? N_IN / 32 : 32;
        MV p = { .n_in = N_IN, .n_out = N_OUT, .x_off = 0, .x_stride = N_IN, .y_off = y, .y_stride = N_OUT, .lanes = L, .n_tok = T, .x_div = 1 };
        [e setBytes:&p length:sizeof p atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((N_OUT + 256 / L - 1) / (256 / L), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        MM p = { .n_in = N_IN, .n_out = N_OUT, .row_bytes = rb, .x_off = 0, .x_stride = N_IN, .y_off = y, .y_stride = N_OUT, .T = T, .x_div = 1 };
        [e setBytes:&p length:sizeof p atIndex:3];
        int nr = !strncmp(kname, "mm_", 3) ? 32 : !strncmp(kname, "mh64", 4) ? 64 : 128;
        if (nr != 32) [e setBuffer:X offset:0 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((N_OUT + 63) / 64, (T + nr - 1) / nr, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) { fprintf(stderr, "%s: GPU error\n", kname); exit(1); }
    double md = 0, mr = 0;
    for (int i = 0; i < T * N_OUT; i++) { md = fmax(md, fabs(a[y + i] - ref[i])); mr = fmax(mr, fabs(ref[i])); }
    return md / mr;
}

int main(void) {
    @autoreleasepool {
    dev = MTLCreateSystemDefaultDevice();
    NSError *err = nil;
    NSString *src = [[NSString alloc] initWithBytes:kernels_metal length:kernels_metal_len encoding:NSUTF8StringEncoding];
    MTLCompileOptions *opt = [MTLCompileOptions new];
    opt.languageVersion = MTLLanguageVersion4_0;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) { fprintf(stderr, "metal compile: %s\n", err.localizedDescription.UTF8String); return 1; }

    const struct { uint32_t t; const char *name; } types[] = {
        { T_Q2_K, "q2_K" }, { T_Q3_K, "q3_K" }, { T_Q4_K, "q4_K" }, { T_Q5_K, "q5_K" }, { T_Q6_K, "q6_K" }, { T_Q8_0, "q8_0" } };
    int bad = 0;
    for (int sz = 0; sz < 2; sz++) {
    N_IN = sz ? 2048 : 512;
    printf("n_in %d\n", N_IN);
    float *w = malloc(sizeof(float) * N_IN * N_OUT), *x = malloc(sizeof(float) * T_MM * N_IN);
    float *dq = malloc(sizeof(float) * N_IN * N_OUT), *gg = malloc(sizeof(float) * N_IN * N_OUT);
    double *ref = malloc(sizeof(double) * T_MM * N_OUT);
    for (int i = 0; i < N_IN * N_OUT; i++) w[i] = frand() * (1 + (i % 97 == 0) * 4);   // some outliers per row
    for (int i = 0; i < T_MM * N_IN; i++) x[i] = frand();
    for (size_t ti = 0; ti < sizeof types / sizeof *types; ti++) {
        uint32_t t = types[ti].t;
        size_t rb = row_bytes(t, N_IN);
        if (rb != ggml_row_size((enum ggml_type)t, N_IN)) { printf("%s: row bytes %zu vs ggml %zu\n", types[ti].name, rb, ggml_row_size((enum ggml_type)t, N_IN)); bad = 1; continue; }
        id<MTLBuffer> W = [dev newBufferWithLength:rb * N_OUT options:MTLResourceStorageModeShared];
        ggml_quantize_chunk((enum ggml_type)t, w, W.contents, 0, N_OUT, N_IN, NULL);
        ggml_get_type_traits((enum ggml_type)t)->to_float(W.contents, gg, (int64_t)N_IN * N_OUT);
        double dd = 0;
        for (int r = 0; r < N_OUT; r++) dequant_row(t, (uint8_t *)W.contents + r * rb, dq + r * N_IN, N_IN);
        for (int i = 0; i < N_IN * N_OUT; i++) dd = fmax(dd, fabs(dq[i] - gg[i]));
        double qe = 0, qr = 0;   // quantization error, for scale
        for (int i = 0; i < N_IN * N_OUT; i++) { qe += (dq[i] - w[i]) * (dq[i] - w[i]); qr += w[i] * w[i]; }
        for (int tk = 0; tk < T_MM; tk++)
            for (int r = 0; r < N_OUT; r++) {
                double s = 0;
                for (int k = 0; k < N_IN; k++) s += (double)dq[r * N_IN + k] * x[tk * N_IN + k];
                ref[tk * N_OUT + r] = s;
            }
        char kn[32];
        snprintf(kn, sizeof kn, "mv_%s", types[ti].name);    double e_mv = run(lib, kn, W, rb, T_MV, x, ref);
        snprintf(kn, sizeof kn, "mm_%s", types[ti].name);    double e_mm = run(lib, kn, W, rb, T_MM, x, ref);
        snprintf(kn, sizeof kn, "mh64_%s", types[ti].name);  double e_64 = run(lib, kn, W, rb, T_MM, x, ref);
        snprintf(kn, sizeof kn, "mh128_%s", types[ti].name); double e_128 = run(lib, kn, W, rb, T_MM, x, ref);
        int b = dd > 0 || e_mv > 1e-5 || e_mm > 1e-5 || e_64 > 2e-3 || e_128 > 2e-3;   // mh: half activations
        printf("%-5s rms quant error %.4f | dequant vs ggml %.1e | mv %.1e mm %.1e mh64 %.1e mh128 %.1e %s\n", types[ti].name,
               sqrt(qe / qr), dd, e_mv, e_mm, e_64, e_128, b ? "FAILED" : "ok");
        bad |= b;
    }
    {   // nvfp4 (Inkling experts): dequant only, no Metal matmul yet
        size_t rb = row_bytes(T_NVFP4, N_IN);
        uint8_t *W = malloc(rb * N_OUT);
        int b = rb != ggml_row_size((enum ggml_type)T_NVFP4, N_IN);
        double dd = 0, qe = 0, qr = 0;
        if (!b) {
            ggml_quantize_chunk((enum ggml_type)T_NVFP4, w, W, 0, N_OUT, N_IN, NULL);
            ggml_get_type_traits((enum ggml_type)T_NVFP4)->to_float(W, gg, (int64_t)N_IN * N_OUT);
            for (int r = 0; r < N_OUT; r++) dequant_row(T_NVFP4, W + r * rb, dq + r * N_IN, N_IN);
            for (int i = 0; i < N_IN * N_OUT; i++) { dd = fmax(dd, fabs(dq[i] - gg[i])); qe += (dq[i] - w[i]) * (dq[i] - w[i]); qr += w[i] * w[i]; }
            b = dd > 0 || !(qe < qr * 0.05);
        }
        printf("nvfp4 rms quant error %.4f | dequant vs ggml %.1e %s\n", sqrt(qe / qr), dd, b ? "FAILED" : "ok");
        bad |= b; free(W);
    }
    free(w); free(x); free(dq); free(gg); free(ref);
    }
    printf("%s\n", bad ? "FAILED" : "OK");
    return bad;
    }
}
