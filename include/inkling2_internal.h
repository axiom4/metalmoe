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
    // DSpark features: taps [n_taps][E], the residual input of the layer visits tap_ids (a visit count past the last
    // one: the final normed output); filled by ink2_step when taps is set
    float *taps; int tap_ids[8], n_taps;
    struct ink2_gpu *gpu;   // inkling2_metal.m, NULL until ink2_gpu_init
};

// DSpark drafter (ink2_dspark.c; on the GPU, inkling2_metal.m)
#define DS_BLK 8     // block rows: the anchor and 7 masks
#define DS_RANK 256  // Markov head
#define DS_WIN 1024  // context window of draft layers 0 and 2
struct ink2_dspark {
    ink2 *m;
    const uint8_t *map; size_t map_n;
    int E, H, KV, D, FF, n_draft;
    W q[3], k[3], v[3], o[3], kc[3], vc[3], gate[3], up[3], down[3], ho, w1, rnn;
    float *qn[3], *kn[3], *kcn[3], *in_norm[3], *post_norm[3], *dflare[3], *norm, *mask, *mk_norm, *ho_b, *rnn_b, *tok_norm;
    float mix[4][4];
    float *K[3], *V[3], *frnn;   // CPU path: per position [KV * D] per layer, the Markov state input [E]
    int n_ctx;
    float temp, min_p, top_p; int top_k; uint64_t seed;   // ink2_spec_next sampling (temp 0: greedy)
    float acc; int pause, fixed;                           // how often a draft was right lately; plain steps to go; always n_draft drafts
    long n_steps, n_tok;                                   // verify steps, tokens they gave
};
int ink2_dspark_gpu_init(struct ink2_dspark *d);   // weights and context cache on the GPU; the target then feeds it
int ink2_dspark_gpu_draft(struct ink2_dspark *d, int32_t anchor, int pos, int n, int32_t *out);
float *ink2_verify_gpu(ink2 *m, const int32_t *tok, int n);   // n <= DS_BLK tokens; raw logits [n][n_vocab_pad]
void ink2_gpu_keep(ink2 *m, int n_past);                        // after verify: keep the first n_past - (start) tokens

#endif
