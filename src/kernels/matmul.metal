// Matmuls over quantized weights: matvec (small T), simdgroup tiles (METALMOE_MM=simd), tensor-unit tiles (mh).
// ---------------------------------------------------------------- matvec (T small): p.lanes threads per row
// y[slot][row] = W_e[row] . x[slot], W_e = W + ids[slot]*e_stride when e_stride != 0 (MoE decode)
// Each thread takes 32-element chunks lanes apart; short rows (lanes < 32) share a simdgroup, so every lane loads
// (one row per simdgroup left 3/4 of the lanes idle at n_in = 256). Dense weights: the n_tok tokens of a block reuse
// each chunk from cache instead of streaming W once per token. NT accumulators: mv_* up to 4 tokens, mv8_* up to
// MV_MAX_T (8 registers cost T 1-4 about 10%).
#define MV_KERNEL(NAME, CHUNK, ROWBYTES, NT)                                                          \
kernel void NAME(device const uchar *W [[buffer(0)]], device float *A [[buffer(1)]],                  \
                 device const int *ids [[buffer(2)]], constant MV &p [[buffer(3)]],                    \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    uint L = p.lanes, row = tg.x * (256 / L) + tid / L, j = tid % L, slot = tg.y;                      \
    int ex = p.e_stride ? ids[slot] : 0, ws = p.tbl_off ? ids[p.tbl_off + ex] : ex;                    \
    if ((p.shadow == 1 && ws < 0) || (p.shadow == 2 && ws >= 0)) return;                               \
    if (p.shadow == 2) ws = ex;                                                                        \
    device const uchar *w = W + p.w_off + (ulong)ws * p.e_stride + (ulong)row * (ROWBYTES);            \
    device const float *x = A + p.x_off + (slot / p.x_div) * p.x_stride;                               \
    float a[NT] = {};                                                                                  \
    if (row < p.n_out)                                                                                 \
        for (uint c = j; c < p.n_in / 32; c += L) {                                                    \
            float4 wc[8]; CHUNK(w, c, wc);                                                             \
            for (uint t = 0; t < p.n_tok; t++) a[t] += dot32(wc, x + t * p.x_stride + c * 32);         \
        }                                                                                              \
    for (uint t = 0; t < p.n_tok; t++) {                                                               \
        float v = a[t];                                                                                \
        for (uint o = L / 2; o > 0; o >>= 1) v += simd_shuffle_xor(v, o);                              \
        if (row >= p.n_out || j) continue;                                                             \
        uint ys = slot + t;                                                                            \
        if (p.lo_lr) {                                                                                 \
            v /= p.lo_h;                                                                               \
            if (row >= p.lo_lr) { A[p.inj_off + ys * p.lo_h + row - p.lo_lr] = v; continue; }          \
            v = silu(v);                                                                               \
        }                                                                                              \
        A[p.y_off + ys * p.y_stride + row] = v;                                                        \
    }                                                                                                  \
}
// SwiGLU in one pass (decode, up to 4 tokens): gate and up rows share the x loads, no swiglu dispatch and barrier after.
// No shadow experts (their up copy lives elsewhere): the host falls back to two matvecs and swiglu.
#define MVG_KERNEL(NAME, CHUNK, ROWBYTES)                                                             \
kernel void NAME(device const uchar *W [[buffer(0)]], device float *A [[buffer(1)]],                  \
                 device const int *ids [[buffer(2)]], constant MV &p [[buffer(3)]],                    \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    uint L = p.lanes, row = tg.x * (256 / L) + tid / L, j = tid % L, slot = tg.y;                      \
    int ex = p.e_stride ? ids[slot] : 0, ws = p.tbl_off ? ids[p.tbl_off + ex] : ex;                    \
    device const uchar *w = W + p.w_off + (ulong)ws * p.e_stride + (ulong)row * (ROWBYTES), *u = w + p.glu_off; \
    device const float *x = A + p.x_off + (slot / p.x_div) * p.x_stride;                               \
    float a[4] = {}, b[4] = {};                                                                        \
    if (row < p.n_out)                                                                                 \
        for (uint c = j; c < p.n_in / 32; c += L) {                                                    \
            float4 wc[8], uc[8]; CHUNK(w, c, wc); CHUNK(u, c, uc);                                     \
            for (uint t = 0; t < p.n_tok; t++) {                                                       \
                a[t] += dot32(wc, x + t * p.x_stride + c * 32); b[t] += dot32(uc, x + t * p.x_stride + c * 32); \
            }                                                                                          \
        }                                                                                              \
    for (uint t = 0; t < p.n_tok; t++) {                                                               \
        float v = a[t], v2 = b[t];                                                                     \
        for (uint o = L / 2; o > 0; o >>= 1) v += simd_shuffle_xor(v, o), v2 += simd_shuffle_xor(v2, o); \
        if (row >= p.n_out || j) continue;                                                             \
        A[p.y_off + (slot + t) * p.y_stride + row] = silu(v) * v2;                                     \
    }                                                                                                  \
}
MVG_KERNEL(mvg_q8_0, chunk_q8_0, (p.n_in / 32) * 34)
MVG_KERNEL(mvg_q4_K, chunk_q4_K, (p.n_in / 256) * 144)
MVG_KERNEL(mvg_q2_K, chunk_q2_K, (p.n_in / 256) * 84)
MVG_KERNEL(mvg_q3_K, chunk_q3_K, (p.n_in / 256) * 110)
MVG_KERNEL(mvg_q5_K, chunk_q5_K, (p.n_in / 256) * 176)
MVG_KERNEL(mvg_q6_K, chunk_q6_K, (p.n_in / 256) * 210)
MVG_KERNEL(mvg_bf16, chunk_bf16, p.n_in * 2)
MVG_KERNEL(mvg_f32, chunk_f32, p.n_in * 4)
MVG_KERNEL(mvg_nvfp4, chunk_nvfp4, (p.n_in / 64) * 36)
MVG_KERNEL(mvg_mxfp4, chunk_mxfp4, (p.n_in / 32) * 17)
MV_KERNEL(mv_q8_0, chunk_q8_0, (p.n_in / 32) * 34, 4)
MV_KERNEL(mv8_q8_0, chunk_q8_0, (p.n_in / 32) * 34, MV_MAX_T)
MV_KERNEL(mv_q4_K, chunk_q4_K, (p.n_in / 256) * 144, 4)
MV_KERNEL(mv8_q4_K, chunk_q4_K, (p.n_in / 256) * 144, MV_MAX_T)
MV_KERNEL(mv_q2_K, chunk_q2_K, (p.n_in / 256) * 84, 4)
MV_KERNEL(mv8_q2_K, chunk_q2_K, (p.n_in / 256) * 84, MV_MAX_T)
MV_KERNEL(mv_q3_K, chunk_q3_K, (p.n_in / 256) * 110, 4)
MV_KERNEL(mv8_q3_K, chunk_q3_K, (p.n_in / 256) * 110, MV_MAX_T)
MV_KERNEL(mv_q5_K, chunk_q5_K, (p.n_in / 256) * 176, 4)
MV_KERNEL(mv8_q5_K, chunk_q5_K, (p.n_in / 256) * 176, MV_MAX_T)
MV_KERNEL(mv_q6_K, chunk_q6_K, (p.n_in / 256) * 210, 4)
MV_KERNEL(mv8_q6_K, chunk_q6_K, (p.n_in / 256) * 210, MV_MAX_T)
MV_KERNEL(mv_bf16, chunk_bf16, p.n_in * 2, 4)
MV_KERNEL(mv8_bf16, chunk_bf16, p.n_in * 2, MV_MAX_T)
MV_KERNEL(mv_f32, chunk_f32, p.n_in * 4, 4)
MV_KERNEL(mv8_f32, chunk_f32, p.n_in * 4, MV_MAX_T)
MV_KERNEL(mv_nvfp4, chunk_nvfp4, (p.n_in / 64) * 36, 4)
MV_KERNEL(mv8_nvfp4, chunk_nvfp4, (p.n_in / 64) * 36, MV_MAX_T)
MV_KERNEL(mv_mxfp4, chunk_mxfp4, (p.n_in / 32) * 17, 4)
MV_KERNEL(mv8_mxfp4, chunk_mxfp4, (p.n_in / 32) * 17, MV_MAX_T)

// scales and mins of chunks 2k and 2k + 1 of the superblock whose first 16 bytes are h; returns (d, dmin) (as q4k_scale)
static inline float2 q4k_scales(uint4 h, uint k, thread float2 &s, thread float2 &m) {
    uint sc = k < 2 ? h.y & 0x3F3F3F3Fu : (h.w & 0x0F0F0F0Fu) | ((h.y >> 2) & 0x30303030u);
    uint mn = k < 2 ? h.z & 0x3F3F3F3Fu : ((h.w >> 4) & 0x0F0F0F0Fu) | ((h.z >> 2) & 0x30303030u);
    uint sh = 16 * (k & 1);
    s = float2(as_type<uchar2>(ushort(sc >> sh))); m = float2(as_type<uchar2>(ushort(mn >> sh)));
    return float2(as_type<half2>(h.x));
}
// q4_K matvec of one token, dense weights (Muse Glimmer decode): 8 lanes per row, 32 rows per threadgroup; a lane takes
// 64 values at a time (both nibbles of 32 bytes, read as two uint4), and the mins cost one sum of x per 32 values:
// row . x = d sum_j s_j (q_j . x_j) - dm sum_j m_j sum(x_j). About 85% of the memory bandwidth on an M5 Max (mv_q4_K: 50%).
// GLU: the up matrix (glu_off bytes on) over the same x too, y = silu(gate . x) * (up . x).
#define MV1_LANES 8
template <bool GLU>
kernel void mv1_q4(device const uchar *W [[buffer(0)]], device float *A [[buffer(1)]], constant MV &p [[buffer(3)]],
                   uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint j = tid % MV1_LANES, row = tg * (256 / MV1_LANES) + tid / MV1_LANES;
    if (row >= p.n_out) return;
    device const uchar *w = W + p.w_off + (ulong)row * (p.n_in / 256 * 144);
    device const float4 *x = (device const float4 *)(A + p.x_off);
    float a[2] = {};
    for (uint c = j; c < p.n_in / 64; c += MV1_LANES) {
        float4 x0[8], x1[8], t0 = 0, t1 = 0;
        for (int l = 0; l < 8; l++) { x0[l] = x[c * 16 + l]; t0 += x0[l]; }
        for (int l = 0; l < 8; l++) { x1[l] = x[c * 16 + 8 + l]; t1 += x1[l]; }
        float2 sx = float2(t0.x + t0.y + t0.z + t0.w, t1.x + t1.y + t1.z + t1.w);
        uint k = c & 3;   // chunks 2k (low nibbles) and 2k + 1 (high) of superblock c / 4
        for (int i = 0; i < (GLU ? 2 : 1); i++) {
            device const uint4 *b = (device const uint4 *)(w + (c >> 2) * 144 + (i ? p.glu_off : 0));
            uint4 h = b[0], q0 = b[1 + 2 * k], q1 = b[2 + 2 * k];
            float2 s, m, d = q4k_scales(h, k, s, m);
            uint4 l0 = q0 & 0x0F0F0F0Fu, l1 = q1 & 0x0F0F0F0Fu, h0 = (q0 >> 4) & 0x0F0F0F0Fu, h1 = (q1 >> 4) & 0x0F0F0F0Fu;
            float2 v = 0;
            for (int l = 0; l < 4; l++)
                v += float2(dot(float4(as_type<uchar4>(l0[l])), x0[l]) + dot(float4(as_type<uchar4>(l1[l])), x0[4 + l]),
                            dot(float4(as_type<uchar4>(h0[l])), x1[l]) + dot(float4(as_type<uchar4>(h1[l])), x1[4 + l]));
            a[i] += d.x * dot(s, v) - d.y * dot(m, sx);
        }
    }
    float2 v = float2(a[0], a[1]);
    for (uint o = MV1_LANES / 2; o > 0; o >>= 1) v += simd_shuffle_xor(v, o);
    if (j == 0) A[p.y_off + row] = GLU ? silu(v.x) * v.y : v.x;
}
template [[host_name("mv1_q4_K")]] kernel void mv1_q4<false>(device const uchar *, device float *, constant MV &, uint, uint);
template [[host_name("mvg1_q4_K")]] kernel void mv1_q4<true>(device const uchar *, device float *, constant MV &, uint, uint);

// ---------------------------------------------------------------- matmul (T large): 64 rows x 32 columns per threadgroup
// Columns are tokens, or (MoE) the entries of expert e's list: entry v -> x row v / x_div, y row v. HALF, and in mh
// QT 30 and 0: rows of bf16 or f32 weights may end in half a chunk (n_in a multiple of 16), zeros fill it.
#define MM_KERNEL(NAME, DQ, HALF)                                                                      \
kernel void NAME(device const uchar *W [[buffer(0)]], device float *A [[buffer(1)]],                  \
                 device const int *I [[buffer(2)]], constant MM &p [[buffer(3)]],                      \
                 uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],  \
                 uint sg [[simdgroup_index_in_threadgroup]]) {                                         \
    threadgroup float sa[64 * 32], sb[32 * 32];                                                        \
    threadgroup int xr[32], yr[32];                                                                    \
    uint e = tg.z, r0 = tg.x * 64, c0 = tg.y * 32;                                                     \
    uint ncol = p.use_list ? (uint)I[p.cnt_off + e] : p.T;                                             \
    if (c0 >= ncol) return;                                                                            \
    int ws = p.tbl_off ? I[p.tbl_off + e] : (int)e;                                                    \
    if ((p.shadow == 1 && ws < 0) || (p.shadow == 2 && ws >= 0)) return;                               \
    if (p.shadow == 2) ws = e;                                                                         \
    if (tid < 32) {                                                                                    \
        uint c = c0 + tid;                                                                             \
        int v = c < ncol ? (p.use_list ? I[p.list_off + e * p.list_stride + c] : (int)c) : -1;         \
        xr[tid] = v < 0 ? -1 : v / (int)p.x_div; yr[tid] = v;                                          \
    }                                                                                                  \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                   \
    device const uchar *w = W + p.w_off + (ulong)ws * p.e_stride;                                      \
    simdgroup_float8x8 acc[2][4];                                                                      \
    for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0);         \
    uint ar = tid >> 1, ah = tid & 1, bc = tid >> 2, bp = tid & 3;                                     \
    for (uint k0 = 0; k0 < p.n_in; k0 += 32) {                                                         \
        if (r0 + ar < p.n_out && (!HALF || k0 + ah * 16 < p.n_in)) DQ(w + (ulong)(r0 + ar) * p.row_bytes, k0 / 32, ah, sa + ar * 32 + ah * 16); \
        else for (int i = 0; i < 16; i++) sa[ar * 32 + ah * 16 + i] = 0;                               \
        int x = xr[bc];                                                                                \
        for (int i = 0; i < 8; i++)                                                                    \
            sb[bc * 32 + bp * 8 + i] = x < 0 ? 0 : A[p.x_off + (ulong)x * p.x_stride + k0 + bp * 8 + i]; \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
        for (uint kk = 0; kk < 32; kk += 8) {                                                          \
            simdgroup_float8x8 a0, a1, b;                                                              \
            simdgroup_load(a0, sa + (sg * 16) * 32 + kk, 32);                                          \
            simdgroup_load(a1, sa + (sg * 16 + 8) * 32 + kk, 32);                                      \
            for (int j = 0; j < 4; j++) {                                                              \
                simdgroup_load(b, sb + (j * 8) * 32 + kk, 32, 0, true);                                \
                simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);                            \
                simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);                            \
            }                                                                                          \
        }                                                                                              \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                               \
    }                                                                                                  \
    for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++)                                            \
        simdgroup_store(acc[i][j], sa + (sg * 16 + i * 8) * 32 + j * 8, 32);                           \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                   \
    for (uint i = tid; i < 64 * 32; i += 128) {                                                        \
        uint rr = i % 64, cc = i / 64;                                                                 \
        if (r0 + rr < p.n_out && yr[cc] >= 0) A[p.y_off + (ulong)yr[cc] * p.y_stride + r0 + rr] = sa[rr * 32 + cc]; \
    }                                                                                                  \
}
MM_KERNEL(mm_q8_0, dq_q8_0, 0)
MM_KERNEL(mm_q4_K, dq_q4_K, 0)
MM_KERNEL(mm_q2_K, dq_q2_K, 0)
MM_KERNEL(mm_q3_K, dq_q3_K, 0)
MM_KERNEL(mm_q5_K, dq_q5_K, 0)
MM_KERNEL(mm_q6_K, dq_q6_K, 0)
MM_KERNEL(mm_bf16, dq_bf16, 1)
MM_KERNEL(mm_f32, dq_f32, 1)
MM_KERNEL(mm_nvfp4, dq_nvfp4, 0)
MM_KERNEL(mm_mxfp4, dq_mxfp4, 0)

// ---------------------------------------------------------------- matmul, half activations read from device (Metal 4 matmul2d)
// X: half rows of n_in, packed: dense row t = column t; list mode: expert e's entries are rows I[offs_off + e] + c.
// Weights are dequantized 64 x 32 at a time into threadgroup memory; the activation tile is read by matmul2d straight
// from device memory (staging both operands through threadgroup memory ran ~1.8x slower).
template <int NR1, int QT>
kernel void mh(device const uchar *W [[buffer(0)]], device float *A [[buffer(1)]], device const int *I [[buffer(2)]],
               constant MM &p [[buffer(3)]], device half *X [[buffer(4)]],
               uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    threadgroup half sa[64 * 32];
    uint e = tg.z, r0 = tg.x * 64, c0 = tg.y * NR1;
    uint ncol = p.use_list ? (uint)I[p.cnt_off + e] : p.T;
    if (c0 >= ncol) return;
    int ws = p.tbl_off ? I[p.tbl_off + e] : (int)e;
    if ((p.shadow == 1 && ws < 0) || (p.shadow == 2 && ws >= 0)) return;
    if (p.shadow == 2) ws = e;
    int nc = (int)min((uint)NR1, ncol - c0);
    ulong xr = (p.use_list ? (uint)I[p.offs_off + e] : 0) + c0;
    device const uchar *w = W + p.w_off + (ulong)ws * p.e_stride;
    typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> dt;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(32, 64));
    constexpr auto desc = matmul2d_descriptor(64, NR1, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), dt, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); i++) if (cT.is_valid_element(i)) cT[i] = 0;
    uint ar = tid >> 1, ah = tid & 1;
    for (uint k0 = 0; k0 < p.n_in; k0 += 32) {
        threadgroup half *y = sa + ar * 32 + ah * 16;
        if (r0 + ar >= p.n_out || ((QT == 30 || QT == 0) && k0 + ah * 16 >= p.n_in)) for (int i = 0; i < 16; i++) y[i] = 0;
        else {
            device const uchar *row = w + (ulong)(r0 + ar) * p.row_bytes;
            if (QT == 12) dq_q4_K(row, k0 / 32, ah, y);
            else if (QT == 8) dq_q8_0(row, k0 / 32, ah, y);
            else if (QT == 10) dq_q2_K(row, k0 / 32, ah, y);
            else if (QT == 11) dq_q3_K(row, k0 / 32, ah, y);
            else if (QT == 13) dq_q5_K(row, k0 / 32, ah, y);
            else if (QT == 14) dq_q6_K(row, k0 / 32, ah, y);
            else if (QT == 30) dq_bf16(row, k0 / 32, ah, y);
            else if (QT == 39) dq_mxfp4(row, k0 / 32, ah, y);
            else if (QT == 40) dq_nvfp4(row, k0 / 32, ah, y);
            else dq_f32(row, k0 / 32, ah, y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dt tX(X + xr * p.n_in + k0, dextents<int32_t, 2>(32, nc), array<int32_t, 2>({1, (int)p.n_in}));
        op.run(tA, tX, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < cT.get_capacity(); i++) if (cT.is_valid_element(i)) {
        auto id = cT.get_multidimensional_index(i);
        uint cc = id[0], rr = id[1];
        if (r0 + rr >= p.n_out || (int)cc >= nc) continue;
        uint yrow = p.use_list ? (uint)I[p.list_off + e * p.list_stride + c0 + cc] : c0 + cc;
        A[p.y_off + (ulong)yrow * p.y_stride + r0 + rr] = cT[i];
    }
}
#define MH(NR1, QT, NAME) template [[host_name(NAME)]] kernel void mh<NR1, QT>(device const uchar *, device float *, device const int *, constant MM &, device half *, uint3, uint);
MH(64, 10, "mh64_q2_K") MH(128, 10, "mh128_q2_K") MH(64, 11, "mh64_q3_K") MH(64, 13, "mh64_q5_K") MH(64, 14, "mh64_q6_K")
MH(128, 11, "mh128_q3_K") MH(128, 13, "mh128_q5_K") MH(128, 14, "mh128_q6_K")
MH(64, 8, "mh64_q8_0")  MH(64, 12, "mh64_q4_K")  MH(64, 30, "mh64_bf16")  MH(64, 0, "mh64_f32")
MH(128, 8, "mh128_q8_0") MH(128, 12, "mh128_q4_K") MH(128, 30, "mh128_bf16") MH(128, 0, "mh128_f32")
MH(64, 40, "mh64_nvfp4") MH(128, 40, "mh128_nvfp4") MH(64, 39, "mh64_mxfp4") MH(128, 39, "mh128_mxfp4")

// mh for dense q4_K weights (Muse Glimmer): 64 x 64 weight tiles, each thread using both nibbles of the 16 bytes it
// reads, so half the loads and barriers. The cost hardly depends on the columns up to 32 (dequantizing dominates).
template <int NR1>
kernel void mq4(device const uchar *W [[buffer(0)]], device float *A [[buffer(1)]], constant MM &p [[buffer(3)]], device half *X [[buffer(4)]],
                uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    threadgroup half sa[64 * 64];
    uint r0 = tg.x * 64, c0 = tg.y * NR1, ar = tid >> 1, ah = tid & 1;
    int nc = (int)min((uint)NR1, p.T - c0);
    typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> dt;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(64, 64));
    constexpr auto desc = matmul2d_descriptor(64, NR1, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), dt, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); i++) if (cT.is_valid_element(i)) cT[i] = 0;
    device const uchar *row = W + p.w_off + (ulong)min(r0 + ar, p.n_out - 1) * p.row_bytes;   // rows past the end: not stored
    threadgroup half4 *y = (threadgroup half4 *)(sa + ar * 64 + ah * 16);
    for (uint c = 0; c < p.n_in / 64; c++) {
        device const uint4 *b = (device const uint4 *)(row + (c >> 2) * 144);
        float2 s, m, d = q4k_scales(b[0], c & 3, s, m); s *= d.x; m *= d.y;
        uint4 q = b[1 + 2 * (c & 3) + ah], lo = q & 0x0F0F0F0Fu, hi = (q >> 4) & 0x0F0F0F0Fu;
        for (int i = 0; i < 4; i++) {
            y[i] = half4(s.x * float4(as_type<uchar4>(lo[i])) - m.x);
            y[8 + i] = half4(s.y * float4(as_type<uchar4>(hi[i])) - m.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dt tX(X + (ulong)c0 * p.n_in + c * 64, dextents<int32_t, 2>(64, nc), array<int32_t, 2>({1, (int)p.n_in}));
        op.run(tA, tX, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < cT.get_capacity(); i++) if (cT.is_valid_element(i)) {
        auto id = cT.get_multidimensional_index(i);
        if (r0 + id[1] < p.n_out && (int)id[0] < nc) A[p.y_off + (ulong)(c0 + id[0]) * p.y_stride + r0 + id[1]] = cT[i];
    }
}
#define MQ4(NR1, NAME) template [[host_name(NAME)]] kernel void mq4<NR1>(device const uchar *, device float *, constant MM &, device half *, uint2, uint);
MQ4(32, "mq32_q4_K") MQ4(64, "mq64_q4_K") MQ4(128, "mq128_q4_K")

// X[r][k] = half(A[x_off + src(r) * x_stride + k]), src(r) = r (dense) or I[prow_off + r] / x_div (MoE packed rows)
kernel void pack_half(device const float *A [[buffer(0)]], device const int *I [[buffer(1)]], constant PK &p [[buffer(2)]],
                      device half *X [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    uint r = i / (p.n_in / 4), k = (i % (p.n_in / 4)) * 4;
    if (r >= p.rows) return;
    uint src = p.use_list ? (uint)I[p.prow_off + r] / p.x_div : r;
    float4 v = *(device const float4 *)(A + p.x_off + (ulong)src * p.x_stride + k);
    *(device half4 *)(X + (ulong)r * p.n_in + k) = half4(clamp(v, -65504.0f, 65504.0f));
}
