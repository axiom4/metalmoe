// Encoding helpers shared by the Metal hosts of Inkling 2, Glimmer, Mistral 5 and the image encoder (metalmoe_metal.m has its own).
#pragma once
#include "metal_gpu.h"
#include "quant.h"
#include <time.h>

#define NONE (~0u)
static inline uint32_t region(size_t *top, size_t n) { uint32_t o = (uint32_t)*top; *top += (n + 63) & ~(size_t)63; return o; }

// one command buffer being encoded; T: its tokens (rows), m: the engine
typedef struct {
    void *m; gpu *g; id<MTLCommandBuffer> cb; id<MTLComputeCommandEncoder> e;
    id<MTLBuffer> A;   // what the matmuls read and write, nil: g->act
    int T, pos0, par, first, ckpt;   // ckpt: a speculative step, its recurrent states are logged token by token
    int tile;                        // matmuls by q4_K weights with the tile kernels, half activations from 2 tokens on
    uint32_t packed;
} pass;
static inline void open_enc(pass *b) { b->e = [b->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; }
static inline int cb_run(pass *b, const char *who) {
    [b->e endEncoding]; [b->cb commit]; [b->cb waitUntilCompleted];
    if (b->cb.status != MTLCommandBufferStatusError) return 0;
    fprintf(stderr, "%s GPU: %s\n", who, b->cb.error.localizedDescription.UTF8String);
    return -1;
}
// METALMOE_PROF=1: split the command buffer at each stage boundary and sum the GPU time per label
static double prof_t[16]; static const char *prof_n[16];
static inline void stage(pass *b, int id, const char *name) {
    static int on = -1;
    if (on < 0) on = getenv("METALMOE_PROF") != NULL;
    if (!on) return;
    double t = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;   // for a buffer that starts with a wait: it reports no start time
    [b->e endEncoding]; [b->cb commit]; [b->cb waitUntilCompleted];
    prof_n[id] = name; prof_t[id] += b->cb.GPUEndTime - (b->cb.GPUStartTime > t ? b->cb.GPUStartTime : t);
    b->cb = [b->g->cq commandBuffer]; open_enc(b);
}
static inline void prof_dump(void) {
    for (int i = 0; i < 16; i++) if (prof_n[i]) fprintf(stderr, "  %-10s %8.1f ms\n", prof_n[i], prof_t[i] * 1e3);
    memset(prof_t, 0, sizeof prof_t);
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
    wchunk *c = chunk_of(g, w); id<MTLBuffer> A = b->A ? b->A : g->act;
    uint32_t n_in = (uint32_t)w->ne0, no = (uint32_t)w->ne1;
    uint64_t off = (uint64_t)((const uint8_t *)w->d - c->base);
    if (!ys) ys = no;
    bool q4 = b->tile && wt == WT_Q4_K, tensor = T > (q4 ? 1 : MV_MAX_T) && g->tensor_mm && !f32;
    if (tensor && !(b->par && b->packed == x)) {
        PK p = { .n_in = n_in, .rows = (uint32_t)T, .x_off = x, .x_stride = n_in, .prow_off = g->i_prow, .x_div = 1 };
        if (b->par) b->first = 1;   // xh may still be read by the matmuls of another x
        bind(b, 0, A); bind(b, 1, g->I); ARGS(b, 2, p); bind(b, 3, g->xh);
        grid(b, g->pack_half, (NSUInteger)T * n_in / 4);
        b->packed = x; b->first = 1;   // the matmuls wait for it
    }
    bind(b, 0, c->buf); bind(b, 1, A); bind(b, 2, g->I);
    if (T <= MV_MAX_T && !tensor && n_in % 32 == 0) {   // the matvecs read whole chunks
        MV p = { .n_in = n_in, .n_out = no, .w_off = off, .x_off = x, .x_stride = n_in, .y_off = y, .y_stride = ys,
                 .lanes = mv_lanes(n_in), .n_tok = T, .x_div = 1 };
        ARGS(b, 3, p);
        if (q4 && T == 1) run(b, g->mv1_q4_K, (no + 31) / 32, 256);
        else run(b, T <= 4 ? g->mv[wt] : g->mv8[wt], (no + 256 / p.lanes - 1) / (256 / p.lanes), 256);
        return;
    }
    MM p = { .n_in = n_in, .n_out = no, .w_off = off, .row_bytes = row_bytes(w->type, n_in), .x_off = x, .x_stride = n_in,
             .y_off = y, .y_stride = ys, .T = T, .x_div = 1 };
    ARGS(b, 3, p);
    if (tensor) {
        int nc = q4 && T <= 32 ? 32 : T <= 64 ? 64 : 128;
        kpipe k = q4 ? (nc == 32 ? g->mq32_q4_K : nc == 64 ? g->mq64_q4_K : g->mq128_q4_K) : nc == 64 ? g->mh64[wt] : g->mh128[wt];
        bind(b, 4, g->xh); run3(b, k, (no + 63) / 64, (T + nc - 1) / nc, 1, 128);
    } else run3(b, g->mm[wt], (no + 63) / 64, (T + 31) / 32, 1, 128);
}
static inline void rmsn(pass *b, uint32_t n, uint32_t x, uint32_t y, uint32_t ys, uint32_t w, float eps) {   // rows of n, ys apart in y
    IRMS p = { .n = n, .x_off = x, .xs = n, .y_off = y, .ys = ys, .g_off = w, .eps = eps };
    bind(b, 0, b->g->act); bind(b, 1, b->g->S); ARGS(b, 2, p);
    run(b, b->g->ink_rms, b->T, 256);
}
