// Grouped rank-32 updates adapted from TinyLensGpu/utils/fast_nnls/cuda/gpu_large.cu.
// Each system needs one unshifted inverse. No paired Cholesky or half-precision path.
template <bool SIGNED>
__device__ __forceinline__ void update32(const float *a, float *out, const float *__restrict__ panels, int n,
                                         int first, int q, int reveal) {
    int id = blockIdx.x, bj, bi;
    int end = first + q * B;
    if (reveal) {
        bi = max(id * B, end);
        bj = min(id * B, end);
    } else {
        int ii = int((sqrtf(float(8 * id + 1)) - 1.f) * .5f);
        bi = ii * B;
        bj = (id - ii * (ii + 1) / 2) * B;
    }
    const int b = blockIdx.y, tid = threadIdx.x;
    const bool ri = bi >= first && bi < end;
    const bool rj = bj >= first && bj < end;
    int start = max(ri ? (bi - first) / B : 0, rj ? (bj - first) / B : 0);
    a += b * n * n;
    out += b * n * n;
    const int x = tid % 8, y = tid / 8;
    float sum[4][4] = {};
    if (!ri && !rj) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float4 t = *(const float4 *)(a + (bi + y + i * 8) * n + bj + 4 * x);
            sum[i][0] = t.x;
            sum[i][1] = t.y;
            sum[i][2] = t.z;
            sum[i][3] = t.w;
        }
    }
    __shared__ float u[32][33], v[32][33];
    for (int phase = start; phase < q; phase++) {
        const float *p = panels + ((phase * (int)gridDim.y + b) * (n + B)) * B;
#pragma unroll
        for (int i = tid; i < B * B; i += 64) {
            u[i % B][i / B] = p[bi * B + i];
            v[i % B][i / B] = p[bj * B + i];
        }
        float acc[4][4] = {};
        __syncthreads();
#pragma unroll
        for (int l = 0; l < B; l++) {
            float val[4];
#pragma unroll
            for (int j = 0; j < 4; j++)
                val[j] = v[l][4 * x + j];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float z = -u[l][y + i * 8];
                if (SIGNED)
                    z *= p[n * B + l];
#pragma unroll
                for (int j = 0; j < 4; j++)
                    acc[i][j] = fmaf(z, val[j], acc[i][j]);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
#pragma unroll
            for (int j = 0; j < 4; j++)
                sum[i][j] += acc[i][j];
        }
        __syncthreads();
    }
    const bool last = (end == n);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float *dst = out + (bi + y + i * 8) * n + bj + 4 * x;
        if (last) {
            *(float4 *)dst = make_float4(-sum[i][0], -sum[i][1], -sum[i][2], -sum[i][3]);
            if (bi != bj) {
#pragma unroll
                for (int j = 0; j < 4; j++)
                    out[(bj + 4 * x + j) * n + bi + y + i * 8] = -sum[i][j];
            }
        } else
            *(float4 *)dst = make_float4(sum[i][0], sum[i][1], sum[i][2], sum[i][3]);
    }
}

#define GROUPED(NAME, SGN)                                                                                   \
    extern "C" __global__ void __launch_bounds__(64, 6)                                                      \
        NAME(const float *a, float *out, const float *panels, int n, int first, int q, int reveal) {         \
        update32<SGN>(a, out, panels, n, first, q, reveal);                                                  \
    }
GROUPED(grouped32, false)
GROUPED(signed32, true)

// Full FP32 bulk update. Two adjacent panels share one 64x64 output tile.
// Each thread owns 8x8 entries inside a single 32x32 panel pair, so its
// pivot-reset phase is the same for all entries. Keep each rank-32 dot
// product separate before adding it to the previous tile, as in sweep32.
// The input/output can alias. Lower tiles are disjoint, and only the final
// pass writes their mirrors. The diagonal tiles compute both halves.
extern "C" __global__ void __launch_bounds__(64, 4)
    bulk64(const float *a, float *out, const float *__restrict__ panels, int n, int first, int q) {
    const int id = blockIdx.x;
    const int ii = int((sqrtf(float(8 * id + 1)) - 1.f) * .5f);
    int bi = 64 * ii;
    int bj = 64 * (id - ii * (ii + 1) / 2);
    const int end = first + q * B;
    const int b = blockIdx.y, tid = threadIdx.x;
    const int tx = tid % 8, ty = tid / 8;
    const int si = (ty % 4) * 4 + (ty / 4) * 32;
    const int sj = (tx % 4) * 4 + (tx / 4) * 32;
    const int r = bi + si, c = bj + sj;
    const bool valid = r < n && c < n;
    const int up = (r >= first && r < end) ? (r - first) / 32 : -1;
    const int vp = (c >= first && c < end) ? (c - first) / 32 : -1;
    const int reset = max(up, vp);
    a += b * n * n;
    out += b * n * n;
    float sum[8][8] = {};
    if (valid && reset < 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row = r + i % 4 + (i / 4) * 16;
#pragma unroll
            for (int j = 0; j < 8; j += 4) {
                float4 f = *(const float4 *)(a + row * n + c + (j / 4) * 16);
                sum[i][j] = f.x;
                sum[i][j + 1] = f.y;
                sum[i][j + 2] = f.z;
                sum[i][j + 3] = f.w;
            }
        }
    }
    __shared__ float u[32][68], v[32][68];
    for (int phase = 0; phase < q; ++phase) {
        const float *p = panels + ((phase * (int)gridDim.y + b) * (n + B)) * B;
#pragma unroll
        for (int t = tid; t < 64 * 8; t += 64) {
            const int row = t / 8, k = (t % 8) * 4;
            const float4 f = bi + row < n ? ((const float4 *)(p + bi * 32))[t] : make_float4(0, 0, 0, 0);
            const float4 g = bj + row < n ? ((const float4 *)(p + bj * 32))[t] : make_float4(0, 0, 0, 0);
            u[k][row] = f.x;
            u[k + 1][row] = f.y;
            u[k + 2][row] = f.z;
            u[k + 3][row] = f.w;
            v[k][row] = g.x;
            v[k + 1][row] = g.y;
            v[k + 2][row] = g.z;
            v[k + 3][row] = g.w;
        }
        __syncthreads();
        float acc[8][8] = {};
#pragma unroll 8
        for (int l = 0; l < 32; ++l) {
            float x[8], y[8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                x[j] = -u[l][si + (j / 4) * 16 + j % 4];
                y[j] = v[l][sj + (j / 4) * 16 + j % 4];
            }
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++)
                    acc[i][j] = fmaf(x[i], y[j], acc[i][j]);
        }
        if (phase >= reset) {
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++)
                    sum[i][j] += acc[i][j];
        }
        __syncthreads();
    }
    if (!valid)
        return;
#pragma unroll
    for (int i = 0; i < 8; i++) {
#pragma unroll
        for (int j = 0; j < 8; j += 4) {
            const int y = i % 4 + (i / 4) * 16, x = (j / 4) * 16;
            float *dest = out + (r + y) * n + c + x;
            if (end == n) {
                *(float4 *)dest = make_float4(-sum[i][j], -sum[i][j + 1], -sum[i][j + 2], -sum[i][j + 3]);
                if (bi != bj)
                    *(float4 *)(out + (c + y) * n + r + x) =
                        make_float4(-sum[j][i], -sum[j + 1][i], -sum[j + 2][i], -sum[j + 3][i]);
            } else {
                *(float4 *)dest = make_float4(sum[i][j], sum[i][j + 1], sum[i][j + 2], sum[i][j + 3]);
            }
        }
    }
}

template <bool FAST, bool SIGNED, bool DEFER, bool PAIR = false>
__device__ __forceinline__ void finishPanel(float (&block)[B][B + 1], float (&src)[B][B + 1], float *p,
                                            float *diag, int n, int k, int b, int bi, int tid, int x, int y,
                                            float (*left)[B + 1] = nullptr, float (*right)[B + 1] = nullptr) {
    if (tid < 32) {
        float v[B];
#pragma unroll
        for (int j = 0; j < B; j++)
            v[j] = block[j][tid];
        __syncwarp();
        // In the positive sweep each lane owns one pivot. Its rounded
        // square root is needed for the determinant only, not for rsqrtf.
        // Moving those roots to one warp-wide operation avoids 32 serial
        // stores. Keep the signed update and precise division unchanged.
        static_assert(!DEFER || (FAST && !SIGNED), "deferred positive roots only");
        float saved = 0.f;
#pragma unroll
        for (int t = 0; t < B; t++) {
            float base = __shfl_sync(0xffffffffu, v[t], t);
            // The anchored source correction has positive and negative
            // definite principal blocks. Its LDL^T sweep keeps pivot signs.
            float sign = SIGNED ? copysignf(1.f, base) : 1.f;
            if (SIGNED && bi == k && tid == t)
                p[n * B + t] = sign;
            float mag = SIGNED ? fabsf(base) : base;
            float root = __fsqrt_rn(mag);
            float s = FAST ? rsqrtf(mag) : __fdiv_rn(1.f, root);
            float w = (tid == t ? -1.f : v[t]) * s;
            if (DEFER)
                saved = tid == t ? base : saved;
            else if (tid == t && bi == k)
                diag[b * n + k + t] = sign * root;
            v[t] = tid <= t ? -w : 0.f;
#pragma unroll
            for (int j = t + 1; j < B; j++) {
                float q = __shfl_sync(0xffffffffu, w, j);
                v[j] = fmaf(-sign * w, q, tid == t ? 0.f : v[j]);
            }
        }
        if (DEFER && bi == k)
            diag[b * n + k + tid] = __fsqrt_rn(saved);
#pragma unroll
        for (int j = 0; j < B; j++)
            block[tid][j] = v[j];
    }
    __syncthreads();
    // For the two-panel path, keep the current product and the next
    // diagonal block row in this CTA. Each output is accumulated in the
    // same order as the separate panel kernel. All readers finish before
    // the shared storage for the right block is overwritten.
    if constexpr (PAIR) {
        float lhs[4][2] = {}, rhs[4][2] = {};
#pragma unroll
        for (int j = 0; j < B; ++j) {
#pragma unroll
            for (int r = 0; r < 4; r++) {
                float row = bi == k ? 0.f : src[j][y + r * 8];
                float row2 = right[j][y + r * 8];
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    float elt = block[j][x + c * 16];
                    lhs[r][c] = fmaf(row, elt, lhs[r][c]);
                    rhs[r][c] = fmaf(row2, elt, rhs[r][c]);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 4; r++)
#pragma unroll
            for (int c = 0; c < 2; c++) {
                int row = y + 8 * r, col = x + 16 * c;
                float q = bi == k ? -block[row][col] : lhs[r][c];
                p[(bi + row) * B + col] = q;
                left[col][row] = q;
                right[col][row] = rhs[r][c];
            }
        return;
    }
    if (bi == k) {
#pragma unroll
        for (int i = tid; i < B * B; i += 128)
            p[bi * B + i] = -block[i / B][i % B];
        return;
    }
    float vals[4][2] = {};
#pragma unroll
    for (int j = 0; j < B; ++j) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 2; c++)
                vals[r][c] = fmaf(src[j][y + r * 8], block[j][x + c * 16], vals[r][c]);
    }
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int c = 0; c < 2; c++)
            p[(bi + y + r * 8) * B + x + c * 16] = vals[r][c];
}
// Fuse the 32-column pivot with all panel solves. Computing the same small
// inverse on each resident block trades excess arithmetic for one fewer
// launch plus less traffic. No CTA reads another CTA's outputs.
template <bool FAST, bool SIGNED = false, bool DEFER = false>
__device__ __forceinline__ void makePanel(const float *a, float *panels, float *diag, int n, int k) {
    const int b = blockIdx.y, bi = blockIdx.x * B, tid = threadIdx.x;
    const int x = tid % 16, y = tid / 16;
    a += b * n * n;
    float *p = panels + b * (n + B) * B;
    __shared__ float block[B][B + 1], src[B][B + 1];
#pragma unroll
    for (int i = tid; i < B * B; i += 128) {
        int r = i / B, c = i % B;
        block[c][r] = a[(k + r) * n + k + c];
        if (bi > k)
            src[c][r] = a[(bi + r) * n + k + c];
        if (bi < k)
            src[r][c] = a[(k + r) * n + bi + c];
    }
    __syncthreads();
    finishPanel<FAST, SIGNED, DEFER>(block, src, p, diag, n, k, b, bi, tid, x, y);
}
extern "C" __global__ void sweepPanel32(const float *a, float *p, float *d, int n, int k) {
    makePanel<false>(a, p, d, n, k);
}
extern "C" __global__ void fastPanel32(const float *a, float *p, float *d, int n, int k) {
    makePanel<true>(a, p, d, n, k);
}
extern "C" __global__ void latePanel32(const float *a, float *p, float *d, int n, int k) {
    makePanel<true, false, true>(a, p, d, n, k);
}

extern "C" __global__ void signedPanel32(const float *a, float *p, float *d, int n, int k) {
    makePanel<true, true>(a, p, d, n, k);
}

// Compute the next block column inside its consuming CTA.
// For depth 2, a pivot panel only needs two products with the previous panel.
template <bool SIGNED, bool DEFER = false>
__device__ __forceinline__ void revealPanel(const float *a, const float *old, float *panels, float *diag,
                                            int n, int k) {
    const int b = blockIdx.y, bi = blockIdx.x * B, tid = threadIdx.x;
    const int x = tid % 16, y = tid / 16;
    constexpr bool FAST = true;
    a += b * n * n;
    const float *prev = old + b * (n + B) * B;
    float *p = panels + b * (n + B) * B;
    __shared__ float block[B][B + 1], src[B][B + 1];
    __shared__ float left[B][B + 1], right[B][B + 1];
#pragma unroll
    for (int i = tid; i < B * B; i += 128) {
        int r = i / B, c = i % B;
        left[c][r] = prev[(bi + r) * B + c];
        right[c][r] = prev[(k + r) * B + c];
    }
    __syncthreads();
    float acc[4][2] = {}, cross[4][2] = {};
#pragma unroll
    for (int j = 0; j < B; ++j) {
        float v[2] = {right[j][x], right[j][x + 16]};
        float sign = SIGNED ? prev[n * B + j] : 1.f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float d = -right[j][y + r * 8] * sign;
            float q = -left[j][y + r * 8] * sign;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                acc[r][c] = fmaf(d, v[c], acc[r][c]);
                cross[r][c] = fmaf(q, v[c], cross[r][c]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            int row = y + 8 * r, col = x + 16 * c;
            block[col][row] = a[(k + row) * n + k + col] + acc[r][c];
            float v = 0.f;
            if (bi > k)
                v = a[(bi + row) * n + k + col];
            if (bi < k - B)
                v = a[(k + col) * n + bi + row];
            src[col][row] = v + cross[r][c];
        }
    __syncthreads();
    finishPanel<FAST, SIGNED, DEFER>(block, src, p, diag, n, k, b, bi, tid, x, y);
}

extern "C" __global__ void revealPos(const float *a, const float *old, float *p, float *d, int n, int k) {
    revealPanel<false>(a, old, p, d, n, k);
}
extern "C" __global__ void revealLate(const float *a, const float *old, float *p, float *d, int n, int k) {
    revealPanel<false, true>(a, old, p, d, n, k);
}
extern "C" __global__ void revealSigned(const float *a, const float *old, float *p, float *d, int n, int k) {
    revealPanel<true>(a, old, p, d, n, k);
}

// Two positive rank-32 pivot panels in one launch. Each CTA owns the
// entire calculation for one 32-row strip. It recomputes the intermediate
// diagonal strip locally, eliminating the global dependency between panels.
// The first panel writes no part of the input matrix. Both complete panels
// are consumed only by the following, separate rank-64 update.
// The host handles an unpaired tail and all signed pivots separately.
extern "C" __global__ void __launch_bounds__(128, 4)
    doublePanel(const float *a, float *panels, float *diag, int n, int k) {
    const int b = blockIdx.y, bi = blockIdx.x * B, tid = threadIdx.x;
    const int x = tid % 16, y = tid / 16;
    a += b * n * n;
    // k+B is still in the current (not yet swept) normal matrix.
    // Rows in the two pivot panels start at zero in the cross update.
    float front[4][2], back[4][2];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int c = 0; c < 2; c++) {
            int row = y + 8 * r, col = x + 16 * c;
            front[r][c] = a[(k + B + row) * n + k + B + col];
            float v = 0;
            if (bi > k + B)
                v = a[(bi + row) * n + k + B + col];
            if (bi < k)
                v = a[(k + B + col) * n + bi + row];
            back[r][c] = v;
        }

    float *p = panels + b * (n + B) * B;
    __shared__ float block[B][B + 1], src[B][B + 1], left[B][B + 1], right[B][B + 1];
#pragma unroll
    for (int i = tid; i < B * B; i += 128) {
        int r = i / B, c = i % B;
        block[c][r] = a[(k + r) * n + k + c];
        if (bi > k)
            src[c][r] = a[(bi + r) * n + k + c];
        if (bi < k)
            src[r][c] = a[(k + r) * n + bi + c];
        right[c][r] = a[(k + B + r) * n + k + c];
    }
    __syncthreads();
    finishPanel<true, false, true, true>(block, src, p, diag, n, k, b, bi, tid, x, y, left, right);
    __syncthreads();
    float acc[4][2] = {}, cross[4][2] = {};
#pragma unroll
    for (int j = 0; j < B; ++j) {
        float v[2] = {right[j][x], right[j][x + 16]};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float d = -right[j][y + r * 8];
            float q = -left[j][y + r * 8];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                acc[r][c] = fmaf(d, v[c], acc[r][c]);
                cross[r][c] = fmaf(q, v[c], cross[r][c]);
            }
        }
    }
    // The current CTA already has the Schur update for the next panel.
    k += B;
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int c = 0; c < 2; c++) {
            int row = y + 8 * r, col = x + 16 * c;
            block[col][row] = front[r][c] + acc[r][c];
            src[col][row] = back[r][c] + cross[r][c];
        }
    __syncthreads();
    p += gridDim.y * (n + B) * B;
    finishPanel<true, false, true>(block, src, p, diag, n, k, b, bi, tid, x, y);
}
