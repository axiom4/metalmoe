// Inkling 2 model internals, shared by the CPU reference (inkling2.c) and the Metal host (inkling2_metal.m).
#ifndef INKLING2_INTERNAL_H
#define INKLING2_INTERNAL_H
#include "inkling2.h"
#include "gguf.h"
#include <stdint.h>

#define MAX_PHYS 64
#define MAX_SLOT 128
#define MAX_BLOCKS 32

#ifndef WEIGHT_VIEW   // also in metalmoe_internal.h
#define WEIGHT_VIEW
typedef struct { const void *d; uint32_t type; int64_t ne0, ne1, ne2; } W;   // weight view into mmap
#endif

typedef struct {
    int swa;
    W wq, wk, wv, wo, gate, q_clip, sink, rel, rel_bias, rel_clip, k_conv, v_conv, post_conv, ffn_post_conv;
    W attn_norm, q_norm, k_norm, v_norm, k_conv_proj, v_conv_proj;   // SWA: attn_norm; full: the others
    W attn_res_query, ffn_res_query, ffn_norm, gate_inp, probs_b, gate_up, gate_up_s, down, down_s;
    W msg_query, ctrl_down[4], ctrl_gain[4], ctrl_forget[4];         // loop core only
} ink2_layer;

struct ink2 {
    gguf g;
    tokenizer *tok;
    int n_phys, E, n_head, n_kv, D, n_rel, rel_extent, n_swa, conv_k, block, n_expert, n_used, n_ff, n_vocab, n_vocab_pad;
    int loop_start, loop_end, n_pass, rank, n_slot;
    float eps, qk_clip, rel_clip_t, log_alpha, log_floor, w_scale, situ_b, situ_lb, softcap;
    W tok_embd, tok_norm, output, output_norm, output_res_query;
    ink2_layer L[MAX_PHYS];
    float *abl[MAX_PHYS], abl_s[MAX_PHYS]; int abl_k; uint64_t abl_key;   // METALMOE_ABLATE: basis [E][abl_k] and strength per layer
    // state
    int n_ctx, n_past;
    float **kc, **vc;   // per cache slot [n_ctx][n_kv * D], after the convolution, clip and norm
    float **conv;       // per cache slot: the last conv_k - 1 inputs of K, V, attention output, FFN output
    float *logits;
    struct ink2_gpu *gpu;   // inkling2_metal.m, NULL until ink2_gpu_init
};

#endif
