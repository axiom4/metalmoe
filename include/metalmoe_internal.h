// Model structures shared by the CPU path (metalmoe.c) and the Metal path (metalmoe_metal.m).
#pragma once
#include "metalmoe.h"

#define MAX_LAYERS 64
#define MAX_SHARDS 8

#ifndef WEIGHT_VIEW   // also in inkling2_internal.h
#define WEIGHT_VIEW
typedef struct { const void *d; uint32_t type; int64_t ne0, ne1, ne2; } W;   // weight view into mmap
#endif

typedef struct {
    int recurrent, ple, compress, src;   // src: GGUF block index (METALMOE_LOOP repeats blocks)
    W hc_attn_norm, hc_attn_up, hc_attn_down_inject, hc_ffn_norm, hc_ffn_up, hc_ffn_down_inject;
    // linear attention (Gated DeltaNet)
    W qkvz, conv1d, dt_bias, ssm_a, beta_alpha, ssm_norm, ssm_out;
    // full attention
    W wq, wk, wv, q_norm, k_norm, wo;
    W idx_q, idx_k, idx_qn, idx_kn;   // QSA indexer (attention layers with compress > 0)
    // PLE
    W ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
    // MoE
    W gate_inp, gate_exps, up_exps, down_exps, gate_inp_shexp, gate_shexp, up_shexp, down_shexp;
} layer;

struct metalmoe {
    gguf shard[MAX_SHARDS]; int n_shards;
    tokenizer *tok;
    // hparams
    int n_layer, n_embd, hc, hc_lr, n_head, n_head_kv, head_dim, n_rot;
    int idx_n_head, idx_dim, idx_top_k;   // QSA indexer: heads, head size, cells attended (top_k / compress pools + tail)
    int n_expert, n_expert_used, n_ff_exp, n_ff_shexp;
    int ssm_conv_k, ssm_d_state, ssm_n_group, ssm_dt_rank;   // d_state = head dim; n_group = k heads; dt_rank = v heads
    int ple_ngram, ple_heads_per_ngram, ple_conv_k, ple_head_dim, ple_n_heads;
    int64_t ple_eos;
    uint64_t ple_mult[8], ple_off[32], ple_vsz[32];
    float eps, rope_base;
    int n_vocab, n_ctx;
    W tok_embd, output, out_hc_norm, out_hc_down, out_hc_up, ple_table;
    layer L[MAX_LAYERS];
    int has_mtp;   // metalmoe_load_mtp: the nextn layer is L[n_layer]
    W mtp_eh, mtp_enorm, mtp_hnorm, mtp_head_norm, mtp_head_down, mtp_head_up;
    // METALMOE_ABLATE: per layer the basis B [n_embd][abl_k] and strength of a directional-ablation edit (NULL: none)
    float *abl[MAX_LAYERS], abl_s[MAX_LAYERS]; int abl_k; uint64_t abl_key;
    // state
    int n_past;
    int32_t *tokens;                  // history, for the PLE n-gram hash
    float **conv_state, **ssm_state;  // per recurrent layer
    float *ple_hist;                  // PLE conv history [(k-1)*ngram][hc_dim]
    float **kcache, **vcache;         // per attention layer [n_ctx][n_head_kv*head_dim]
    float *rmargin;                   // per position: min router margin over the layers (CPU path)
    uint32_t *route;                  // per position: route signature (route_hash xor over layers and chosen experts)
    float **ikr, **ikp;               // QSA indexer: raw keys of the open pool [kpool][idx_dim], pooled keys [n_ctx/kpool][idx_dim]
    float *logits;
    // images (metalmoe_add_image): embeddings of the image_pad cells from pos (-1: not evaluated yet), grid nx x ny, M-RoPE t
    struct qimage { float *embd; int n, nx, pos, t; } *img; int n_img, img_pad;
    void *gpu;                        // Metal state, NULL until metalmoe_gpu_init
};

// PLE: hash the n-gram ending at position m->n_past and gather its rows into emb [ple_n_heads * ple_head_dim]
void ple_gather(metalmoe *m, int pos, float *emb);   // n-gram rows ending at m->tokens[pos]
// the same in two steps: the table row of each head, then one head's row (a page fault when cold: fetch them in parallel)
void ple_rows(const metalmoe *m, int pos, uint64_t *rows);   // rows[ple_n_heads]
void ple_head(const metalmoe *m, uint64_t row, float *out);  // out[ple_head_dim]


