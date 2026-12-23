// Encoding helpers shared by the Metal hosts src/mistral5.m and src/vit.m (inkling2_metal.m and glimmer.m have their own).
#pragma once
#include "metal_gpu.h"
#include "quant.h"

#define NONE (~0u)
static inline uint32_t region(size_t *top, size_t n) { uint32_t o = (uint32_t)*top; *top += (n + 63) & ~(size_t)63; return o; }

// one command buffer being encoded; T: its tokens (rows), m: the engine
typedef struct { void *m; gpu *g; id<MTLCommandBuffer> cb; id<MTLComputeCommandEncoder> e; int T, pos0, par, first, ckpt; uint32_t packed; } pass;
static inline void open_enc(pass *b) { b->e = [b->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; }
static inline int cb_run(pass *b, const char *who) {
    [b->e endEncoding]; [b->cb commit]; [b->cb waitUntilCompleted];
    if (b->cb.status != MTLCommandBufferStatusError) return 0;
    fprintf(stderr, "%s GPU: %s\n", who, b->cb.error.localizedDescription.UTF8String);
    return -1;
}
static inline void bind(pass *b, int i, id<MTLBuffer> buf) { [b->e setBuffer:buf offset:0 atIndex:i]; }
#define ARGS(b, i, p) [(b)->e setBytes:&(p) length:sizeof(p) atIndex:(i)]
static inline void run3(pass *b, kpipe p, NSUInteger gx, NSUInteger gy, NSUInteger gz, NSUInteger threads) {
    if (!b->par || b->first) [b->e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    b->first = 0;
    [b->e setComputePipelineState:p];
    [b->e dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}
static inline void run(pass *b, kpipe p, NSUInteger groups, NSUInteger threads) { run3(b, p, groups, 1, 1, threads); }
static inline void grid(pass *b, kpipe p, NSUInteger n) { run(b, p, (n + 255) / 256, 256); }
// dispatches between par_begin and par_end are independent; matmuls among them that read the same x pack it once
static inline void par_begin(pass *b) { b->par = 1; b->first = 1; b->packed = NONE; }
static inline void par_end(pass *b) { b->par = 0; }

// Y[T][ne1] = X[T][ne0] W^T, rows of Y ys floats apart (0: ne1). f32: no half activations (discrete choices follow)
static inline void matmul(pass *b, const W *w, uint32_t x, uint32_t y, uint32_t ys, int f32) {
    gpu *g = b->g; int T = b->T, wt = wtype(w->type);
    wchunk *c = chunk_of(g, w);
    uint32_t n_in = (uint32_t)w->ne0, no = (uint32_t)w->ne1;
    uint64_t off = (uint64_t)((const uint8_t *)w->d - c->base);
    if (!ys) ys = no;
    bool tensor = T > MV_MAX_T && g->tensor_mm && !f32;
    if (tensor && !(b->par && b->packed == x)) {
        PK p = { .n_in = n_in, .rows = (uint32_t)T, .x_off = x, .x_stride = n_in, .prow_off = g->i_prow, .x_div = 1 };
        if (b->par) b->first = 1;   // xh may still be read by the matmuls of another x
        bind(b, 0, g->act); bind(b, 1, g->I); ARGS(b, 2, p); bind(b, 3, g->xh);
        grid(b, g->pack_half, (NSUInteger)T * n_in / 4);
        b->packed = x; b->first = 1;   // the matmuls wait for it
    }
    bind(b, 0, c->buf); bind(b, 1, g->act); bind(b, 2, g->I);
    if (T <= MV_MAX_T) {
        MV p = { .n_in = n_in, .n_out = no, .w_off = off, .x_off = x, .x_stride = n_in, .y_off = y, .y_stride = ys,
                 .lanes = mv_lanes(n_in), .n_tok = T, .x_div = 1 };
        ARGS(b, 3, p);
        run(b, T <= 4 ? g->mv[wt] : g->mv8[wt], (no + 256 / p.lanes - 1) / (256 / p.lanes), 256);
        return;
    }
    MM p = { .n_in = n_in, .n_out = no, .w_off = off, .row_bytes = row_bytes(w->type, n_in), .x_off = x, .x_stride = n_in,
             .y_off = y, .y_stride = ys, .T = T, .x_div = 1 };
    ARGS(b, 3, p);
    if (tensor) { bind(b, 4, g->xh); run3(b, T <= 64 ? g->mh64[wt] : g->mh128[wt], (no + 63) / 64, T <= 64 ? 1 : (T + 127) / 128, 1, 128); }
    else run3(b, g->mm[wt], (no + 63) / 64, (T + 31) / 32, 1, 128);
}
static inline void rmsn(pass *b, uint32_t n, uint32_t x, uint32_t y, uint32_t ys, uint32_t w, float eps) {   // rows of n, ys apart in y
    IRMS p = { .n = n, .x_off = x, .xs = n, .y_off = y, .ys = ys, .g_off = w, .eps = eps };
    bind(b, 0, b->g->act); bind(b, 1, b->g->S); ARGS(b, 2, p);
    run(b, b->g->ink_rms, b->T, 256);
}
