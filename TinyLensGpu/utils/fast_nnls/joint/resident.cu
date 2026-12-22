#include <cooperative_groups.h>
namespace cg = cooperative_groups;

template <int SEG, int NW>
__device__ __forceinline__ void resident(const float *a, const float *rhs, const float *v, float *buffer,
                                         int n, int steps) {
    // One warp per row. All row values stay in registers between projections.
    // Match the original four-way accumulation order of evolve32.
    auto group = cg::this_grid();
    int lane = threadIdx.x % 32, row = blockIdx.x * NW + threadIdx.x / 32;
    const int b = blockIdx.y;
    const int r = row < n ? row : 0;
    const int first = (b * n + r) * n;
    float4 cols[SEG];
#pragma unroll
    for (int j = 0; j < SEG; j++) {
        int x = lane + j * 32;
        cols[j] = x < n / 4 ? reinterpret_cast<const float4 *>(a + first)[x] : make_float4(0, 0, 0, 0);
    }
    const float f = rhs[b * n + r], step = v[b * n + r];
    float current = fmaxf(0.f, step * f);
    float *data = buffer + b * 4 * n;
    if (!lane && row < n)
        data[n + r] = current;
    group.sync();
    for (int k = 1; k < steps; k++) {
        float *out = data + ((k & 1) * 2) * n;
        const float4 *y = reinterpret_cast<const float4 *>(data + (((k - 1) & 1) * 2 + 1) * n);
        float p = 0.f, q = 0.f, u = 0.f, z = 0.f;
#pragma unroll
        for (int j = 0; j < SEG; j++) {
            int i = lane + j * 32;
            float4 x = i < n / 4 ? y[i] : make_float4(0, 0, 0, 0);
            p = fmaf(cols[j].x, x.x, p);
            q = fmaf(cols[j].y, x.y, q);
            u = fmaf(cols[j].z, x.z, u);
            z = fmaf(cols[j].w, x.w, z);
        }
        float dot = (p + q) + (u + z);
#pragma unroll
        for (int d = 16; d; d >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, d);
        if (!lane && row < n) {
            float prev = reinterpret_cast<const float *>(y)[row];
            float h = fmaxf(0.f, fmaf(step, f - dot, prev));
            float relax = __fdiv_rn(float(k), float(k + 3));
            out[n + row] = fmaf(relax, h - current, h);
            current = h;
        }
        if (k + 1 < steps)
            group.sync();
    }
    if (!lane && row < n)
        data[2 * ((steps - 1) & 1) * n + row] = current;
}
#define MAKE_KERNEL(N, M)                                                                                  \
    extern "C" __global__ void run##N##x##M(const float *a, const float *b, const float *v, float *buffer, \
                                            int n, int steps) {                                            \
        resident<N, M>(a, b, v, buffer, n, steps);                                                         \
    }
MAKE_KERNEL(8, 8)
MAKE_KERNEL(2, 8)

// The two halves sum columns in the order induced by the first warp shuffle.
// This specialization improves occupancy when there are several 900x900 systems.
extern "C" __global__ void __launch_bounds__(256, 3)
    paired900(const float *a, const float *rhs, const float *stepsize, float *buffer, int n, int steps) {
    constexpr int LANES = 16, ROWS = 16;
    auto grid = cg::this_grid();
    const int lane = threadIdx.x % LANES, row = blockIdx.x * ROWS + threadIdx.x / LANES;
    const int b = blockIdx.y;
    const int r = row < 900 ? row : 0;
    const float4 *matrix = (const float4 *)(a + (b * 900 + r) * 900);
    const int sub = 32 / LANES;
    float4 cache[sub][7];
#pragma unroll
    for (int g = 0; g < sub; ++g)
#pragma unroll
        for (int j = 0; j < 7; ++j)
            cache[g][j] = matrix[j * 32 + g * LANES + lane];
    float4 end = matrix[224];
    float f = rhs[b * 900 + r], h = stepsize[b * 900 + r], current = fmaxf(0.f, h * f);
    float *data = buffer + b * 3600;
    if (!lane && row < 900)
        data[900 + r] = current;
    grid.sync();
    for (int k = 1; k < steps; ++k) {
        float *out = data + ((k & 1) * 1800);
        auto y = (const float4 *)(data + (((k - 1) & 1) * 1800 + 900));
        float dot = 0.f;
#pragma unroll
        for (int g = 0; g < sub; ++g) {
            float p = 0, q = 0, u = 0, z = 0;
#pragma unroll
            for (int j = 0; j < 7; j++) {
                float4 x = y[lane + g * LANES + 32 * j], v = cache[g][j];
                p = fmaf(x.x, v.x, p);
                q = fmaf(x.y, v.y, q);
                u = fmaf(x.z, v.z, u);
                z = fmaf(x.w, v.w, z);
            }
            if (!lane && !g) {
                float4 x = y[224];
                p = fmaf(x.x, end.x, p);
                q = fmaf(x.y, end.y, q);
                u = fmaf(x.z, end.z, u);
                z = fmaf(x.w, end.w, z);
            }
            dot += (p + q) + (u + z);
        }
#pragma unroll
        for (int d = LANES / 2; d; d >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, d, LANES);
        if (!lane && row < 900) {
            float prev = reinterpret_cast<const float *>(y)[row];
            float next = fmaxf(0.f, fmaf(h, f - dot, prev));
            float relax = __fdiv_rn(float(k), float(k + 3));
            out[900 + row] = fmaf(relax, next - current, next);
            current = next;
        }
        if (k + 1 < steps)
            grid.sync();
    }
    if (!lane && row < 900)
        data[1800 * ((steps - 1) & 1) + row] = current;
}
