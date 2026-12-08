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

// ---------------------------------------------------------------- matmul (T large): 64 rows x 32 columns per threadgroup
// Columns are tokens, or (MoE) the entries of expert e's list: entry v -> x row v / x_div, y row v.
#define MM_KERNEL(NAME, DQ)                                                                            \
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
        if (r0 + ar < p.n_out) DQ(w + (ulong)(r0 + ar) * p.row_bytes, k0 / 32, ah, sa + ar * 32 + ah * 16); \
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
MM_KERNEL(mm_q8_0, dq_q8_0)
MM_KERNEL(mm_q4_K, dq_q4_K)
MM_KERNEL(mm_q2_K, dq_q2_K)
MM_KERNEL(mm_q3_K, dq_q3_K)
MM_KERNEL(mm_q5_K, dq_q5_K)
MM_KERNEL(mm_q6_K, dq_q6_K)
MM_KERNEL(mm_bf16, dq_bf16)
MM_KERNEL(mm_f32,  dq_f32)
MM_KERNEL(mm_nvfp4, dq_nvfp4)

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
        if (r0 + ar >= p.n_out) for (int i = 0; i < 16; i++) y[i] = 0;
        else {
            device const uchar *row = w + (ulong)(r0 + ar) * p.row_bytes;
            if (QT == 12) dq_q4_K(row, k0 / 32, ah, y);
            else if (QT == 8) dq_q8_0(row, k0 / 32, ah, y);
            else if (QT == 10) dq_q2_K(row, k0 / 32, ah, y);
            else if (QT == 11) dq_q3_K(row, k0 / 32, ah, y);
            else if (QT == 13) dq_q5_K(row, k0 / 32, ah, y);
            else if (QT == 14) dq_q6_K(row, k0 / 32, ah, y);
            else if (QT == 30) dq_bf16(row, k0 / 32, ah, y);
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
MH(64, 40, "mh64_nvfp4") MH(128, 40, "mh128_nvfp4")

// X[r][k] = half(A[x_off + src(r) * x_stride + k]), src(r) = r (dense) or I[prow_off + r] / x_div (MoE packed rows)
kernel void pack_half(device const float *A [[buffer(0)]], device const int *I [[buffer(1)]], constant PK &p [[buffer(2)]],
                      device half *X [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    uint r = i / (p.n_in / 4), k = (i % (p.n_in / 4)) * 4;
    if (r >= p.rows) return;
    uint src = p.use_list ? (uint)I[p.prow_off + r] / p.x_div : r;
    float4 v = *(device const float4 *)(A + p.x_off + (ulong)src * p.x_stride + k);
    *(device half4 *)(X + (ulong)r * p.n_in + k) = half4(clamp(v, -65504.0f, 65504.0f));
}
