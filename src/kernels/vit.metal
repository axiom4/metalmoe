// ---------------------------------------------------------------- image encoders (host: src/vit.m)
// one thread per pair of a head: values e and e + d of q and k, turned; 2c and 2c + 1 of v
kernel void vit_qkv(device const float *A [[buffer(0)]], device const float *S [[buffer(1)]], device const int *I [[buffer(2)]],
                    constant VIT &p [[buffer(3)]], device half2 *kc [[buffer(4)]], device half2 *vc [[buffer(5)]],
                    device half2 *qh [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    uint W = p.H * p.D / 2, t = i / W, j = i % W, h = j / (p.D / 2), c = j % (p.D / 2), n = p.D / 4, at = p.r0 + t, u = c >= n;
    if (t >= p.T) return;
    float th = float(I[p.at_off + 2 * at + u]) * precise::pow(p.base, -(u ? 4.0f * (c - n) + p.shift : 4.0f * c) / p.D);
    float2 r(precise::cos(th), precise::sin(th));
    uint e = p.split ? h * p.D + c : 2 * j, d = p.split ? p.D / 2 : 1, x = t * 2 * W + e;
    float2 q = float2(A[p.q_off + x], A[p.q_off + x + d]) + float2(S[p.bq + e], S[p.bq + e + d]);
    float2 k = float2(A[p.k_off + x], A[p.k_off + x + d]) + float2(S[p.bk + e], S[p.bk + e + d]);
    qh[((ulong)h * p.T + t) * (p.D / 2) + c] = half2(q.x * r.x - q.y * r.y, q.x * r.y + q.y * r.x);
    kc[(ulong)at * W + j] = half2(k.x * r.x - k.y * r.y, k.x * r.y + k.y * r.x);
    vc[(ulong)at * W + j] = half2(float2(A[p.v_off + 2 * i], A[p.v_off + 2 * i + 1]) + float2(S[p.bv + 2 * j], S[p.bv + 2 * j + 1]));
}
kernel void vit_fold(device float *A [[buffer(0)]], device const int *I [[buffer(1)]], constant VIT &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint W = 4 * p.E, t = i / W, j = i % W;
    if (t >= p.T) return;
    A[p.y_off + i] = A[p.x_off + (ulong)I[p.cell_off + 4 * (p.r0 + t) + (p.cat ? j / p.E : j % 4)] * p.E + (p.cat ? j % p.E : j / 4)];
}
// 2 / sqrt(pi) times the integral of exp(-t^2) up to |x| (Abramowitz and Stegun 7.1.26, error 1.5e-7), with the sign of x
static inline float erf_approx(float x) {
    float a = abs(x), t = 1.0f / (1.0f + 0.3275911f * a);
    return copysign(1.0f - ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * precise::exp(-a * a), x);
}
kernel void vit_gelu(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant VACT &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.T * p.n) return;
    float x = A[p.x_off + i] + S[p.b_off + i % p.n];
    A[p.x_off + i] = 0.5f * x * (1.0f + (p.exact ? erf_approx(x * M_SQRT1_2_F) : precise::tanh(0.79788456f * x * (1.0f + 0.044715f * x * x))));
}
kernel void vit_add(device float *A [[buffer(0)]], device const float *S [[buffer(1)]], constant VACT &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.T * p.n) A[p.x_off + i] += A[p.a_off + i] * S[p.w_off + i % p.n] + S[p.b_off + i % p.n];
}
