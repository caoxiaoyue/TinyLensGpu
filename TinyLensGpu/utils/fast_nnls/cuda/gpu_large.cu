// Packed panel experiment.  Each warp of the large update kernel reads two
// adjacent FP16 values and (optionally) their scaled rounding residuals.
// The on-demand panel factorization still uses the original FP32 entries.
// Only the shifted inverse and the strict upper triangle containing
// the auxiliary inverse use the mixed products. All entries that affect
// the returned Cholesky factor remain in the original FP32 order.
__device__ __forceinline__ unsigned short to_half(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ float to_float(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}
__device__ __forceinline__ uint2 pair16(float a, float b) {
    unsigned short u = to_half(a), v = to_half(b);
    unsigned hi = unsigned(u) | (unsigned(v) << 16);
    unsigned lo = 0;
    {
        unsigned short p = to_half(1024.f * (a - to_float(u)));
        unsigned short q = to_half(1024.f * (b - to_float(v)));
        lo = unsigned(p) | (unsigned(q) << 16);
    }
    return make_uint2(hi, lo);
}
__device__ __forceinline__ int packed_addr(int row, int col) {
    return (row >> 3) * 128 + (col >> 3) * 32 + (row & 7) * 4 + ((col & 7) >> 1);
}
extern "C" __global__ void pack32(float* p, int n) {
    int b = blockIdx.y;
    bool chol = (b & 1);
    int phase = blockIdx.x / (n / 32), tile = blockIdx.x % (n / 32);
    int tid = threadIdx.x;
    p += ((phase * (int)gridDim.y + b) * (n + 32) + tile * 32) * 32;
    float4 v = ((float4*)p)[tid];
    uint2 a = pair16(v.x, v.y), c = pair16(v.z, v.w);
    __syncthreads();
    // A dedicated second bank protects all original Cholesky panels
    // because their lower triangle is still updated in FP32.
    if (chol) p += 4 * (int)gridDim.y * (n + 32) * 32;
    int addr = packed_addr(tid / 8, (tid % 8) * 4);
    ((uint2*)p)[addr] = a;
    ((uint2*)p)[addr + 1] = c;
}
__device__ __forceinline__ uint2 fetch(const float* p, int row, int part, int lane) {
    return ((const uint2*)p)[row * 16 + part * 32 + lane];
}
__device__ __forceinline__ void mma16(float a[4], unsigned x0, unsigned x1, unsigned x2,
                                      unsigned x3, unsigned y0, unsigned y1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3])
        : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(y0), "r"(y1));
}
__device__ __forceinline__ void bulk_mma(const float* a, float* out, const float* panels, int n,
                                         int q, int start, int bi, int bj, bool prior, bool last) {
    int lane = threadIdx.x % 32;
    int ri = bi + 16 * (threadIdx.x / 32), b = blockIdx.y;
    a += b * n * n;
    out += b * n * n;
    float sum[4][4] = {};
    if (prior) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
            for (int k = 0; k < 2; k++) {
                int row = ri + lane / 4 + 8 * k, col = bj + j * 8 + 2 * (lane % 4);
                float2 d = *(const float2*)(a + row * n + col);
                sum[j][2 * k] = d.x;
                sum[j][2 * k + 1] = d.y;
            }
        }
    }
    for (int phase = start; phase < q; phase++) {
        const float* p = panels + (phase * (int)gridDim.y + b) * (n + 32) * 32;
        float hi[4][4] = {};
        float lo[4][4] = {};
#pragma unroll
        for (int t = 0; t < 4; t += 2) {
            uint2 a0 = fetch(p, ri, t, lane);
            uint2 a1 = fetch(p, ri + 8, t, lane);
            uint2 a2 = fetch(p, ri, t + 1, lane);
            uint2 a3 = fetch(p, ri + 8, t + 1, lane);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                uint2 b0 = fetch(p, bj + j * 8, t, lane);
                uint2 b1 = fetch(p, bj + j * 8, t + 1, lane);
                mma16(hi[j], a0.x, a1.x, a2.x, a3.x, b0.x, b1.x);
                {
                    mma16(lo[j], a0.x, a1.x, a2.x, a3.x, b0.y, b1.y);
                    mma16(lo[j], a0.y, a1.y, a2.y, a3.y, b0.x, b1.x);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
            for (int k = 0; k < 4; k++) sum[j][k] -= hi[j][k] + lo[j][k] * (1.f / 1024.f);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
#pragma unroll
        for (int k = 0; k < 2; k++) {
            int row = ri + lane / 4 + 8 * k, col = bj + j * 8 + 2 * (lane % 4);
            float x = sum[j][2 * k], y = sum[j][2 * k + 1];
            if (last) {
                x = -x;
                y = -y;
                if (bi != bj) {
                    out[col * n + row] = x;
                    out[(col + 1) * n + row] = y;
                }
            }
            *(float2*)(out + row * n + col) = make_float2(x, y);
        }
    }
}

// Accumulate several blocks at once. Identity of the pivot, panels and
// accumulation order with the simple rank-32 sweep is intentional.
// A panel is updated immediately before its factorization. At the end of the
// group, one pass propagates all panels to remaining, unfactored entries.
// For overwritten pivot rows/columns, begin at the most recent reset.
// The host always launches 64 threads. This occupancy hint and the GEMV
// unroll factor below were screened together on the RTX 5080.
extern "C" __global__ void __launch_bounds__(64, 6)
    grouped32(const float* a, float* out, const float* __restrict__ panels, int n, int first, int q,
              int reveal) {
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
    const bool chol = (b & 1);
    if (chol) {
        if (bi < end) return;
        if (bj < end) {
            int tmp = bi;
            bi = bj;
            bj = tmp;
        }
    }
    const bool ri = bi >= first && bi < end;
    const bool rj = bj >= first && bj < end;
    int start = max(ri ? (bi - first) / B : 0, rj ? (bj - first) / B : 0);
    if (!reveal && (!chol || bi < end)) {
        if (chol) panels += 4 * (int)gridDim.y * (n + 32) * 32;
        bulk_mma(a, out, panels, n, q, start, bi, bj, !ri && !rj, end == n);
        return;
    }
    a += b * n * n;
    out += b * n * n;
    const int x = tid % 8, y = tid / 8;
    float sum[4][4] = {};
    if (!ri && !rj) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float4 t = *(const float4*)(a + (bi + y + i * 8) * n + bj + 4 * x);
            sum[i][0] = t.x;
            sum[i][1] = t.y;
            sum[i][2] = t.z;
            sum[i][3] = t.w;
        }
    }
    __shared__ float u[32][33], v[32][33];
    for (int phase = start; phase < q; phase++) {
        const float* p = panels + ((phase * (int)gridDim.y + b) * (n + B)) * B;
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
            for (int j = 0; j < 4; j++) val[j] = v[l][4 * x + j];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float z = -u[l][y + i * 8];
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = fmaf(z, val[j], acc[i][j]);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
#pragma unroll
            for (int j = 0; j < 4; j++) sum[i][j] += acc[i][j];
        }
        __syncthreads();
    }
    const bool last = (end == n);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float* dst = out + (bi + y + i * 8) * n + bj + 4 * x;
        if (last) {
            *(float4*)dst = make_float4(-sum[i][0], -sum[i][1], -sum[i][2], -sum[i][3]);
            if (bi != bj) {
#pragma unroll
                for (int j = 0; j < 4; j++) out[(bj + 4 * x + j) * n + bi + y + i * 8] = -sum[i][j];
            }
        } else
            *(float4*)dst = make_float4(sum[i][0], sum[i][1], sum[i][2], sum[i][3]);
    }
}

// Only round the iteration matrix in cheap, recentered updates. "a" is
// scaled by 4096 to reduce FP16 underflow before the one-time conversion.
__device__ __forceinline__ float fp32_from_bits(unsigned short v) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(v));
    return x;
}
__device__ __forceinline__ float matvec_half(const unsigned short* a, const float* y, int n,
                                             int lane) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const ushort4* u = (const ushort4*)a;
    const float4* v = (const float4*)y;
#pragma unroll 8
    for (int j = lane; j < n / 4; j += 32) {
        ushort4 aa = u[j];
        float4 bb = v[j];
        s0 = fmaf(fp32_from_bits(aa.x), bb.x, s0);
        s1 = fmaf(fp32_from_bits(aa.y), bb.y, s1);
        s2 = fmaf(fp32_from_bits(aa.z), bb.z, s2);
        s3 = fmaf(fp32_from_bits(aa.w), bb.w, s3);
    }
    float s = (s0 + s1) + (s2 + s3);
#pragma unroll
    for (int i = 16; i; i >>= 1) s += __shfl_down_sync(0xffffffff, s, i);
    return s * (1.f / 4096.f);
}

extern "C" __global__ void evolve16(const unsigned short* __restrict__ a,
                                    const float* __restrict__ b, const float* __restrict__ v,
                                    float* state, int n, int k, float relax) {
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= n) return;
    const int i = blockIdx.y * n + r;
    const int lane = threadIdx.x % 32;
    float* xout = state + 4 * blockIdx.y * n + 2 * (k & 1) * n;
    const float* x = state + 4 * blockIdx.y * n + 2 * ((k & 1) ^ 1) * n;
    float mv = k ? matvec_half(a + i * n, x + n, n, lane) : 0.f;
    if (!lane) {
        float prev = k ? x[r] : 0.f;
        float p = fmaxf(v[i], 0.f), m = fminf(v[i], 0.f);
        float pos = fmaxf(prev + m, -p);
        float step = fmaf(relax, (b[i] + mv) - pos, prev);
        xout[r] = step;
        xout[n + r] = 2.f * fmaxf(step + m, -p) - step;
    }
}

// Full FP32 bulk update. Two adjacent panels share one 64x64 output tile.
// Each thread owns 8x8 entries inside a single 32x32 panel pair, so its
// pivot-reset phase is the same for all entries. Keep each rank-32 dot
// product separate before adding it to the previous tile, as in sweep32.
// The input/output can alias. Lower tiles are disjoint, and only the final
// pass writes their mirrors. The diagonal tiles compute both halves.
extern "C" __global__ void __launch_bounds__(64, 4)
    bulk64(const float* a, float* out, const float* __restrict__ panels, int n, int first, int q) {
    const int id = blockIdx.x;
    const int ii = int((sqrtf(float(8 * id + 1)) - 1.f) * .5f);
    int bi = 64 * ii;
    int bj = 64 * (id - ii * (ii + 1) / 2);
    const int end = first + q * B;
    const int b = blockIdx.y, tid = threadIdx.x;
    // The Cholesky side needs only remaining lower tiles and the auxiliary
    // upper triangle. Every non-final group ends at a multiple of 128.
    if (b & 1) {
        if (bi < end) return;
        if (bj < end) {
            int tmp = bi;
            bi = bj;
            bj = tmp;
        }
    }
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
                float4 f = *(const float4*)(a + row * n + c + (j / 4) * 16);
                sum[i][j] = f.x;
                sum[i][j + 1] = f.y;
                sum[i][j + 2] = f.z;
                sum[i][j + 3] = f.w;
            }
        }
    }
    __shared__ float u[32][68], v[32][68];
    for (int phase = 0; phase < q; ++phase) {
        const float* p = panels + ((phase * (int)gridDim.y + b) * (n + B)) * B;
#pragma unroll
        for (int t = tid; t < 64 * 8; t += 64) {
            const int row = t / 8, k = (t % 8) * 4;
            const float4 f = bi + row < n ? ((const float4*)(p + bi * 32))[t] : make_float4(0, 0, 0, 0);
            const float4 g = bj + row < n ? ((const float4*)(p + bj * 32))[t] : make_float4(0, 0, 0, 0);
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
                for (int j = 0; j < 8; j++) acc[i][j] = fmaf(x[i], y[j], acc[i][j]);
        }
        if (phase >= reset) {
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) sum[i][j] += acc[i][j];
        }
        __syncthreads();
    }
    if (!valid) return;
#pragma unroll
    for (int i = 0; i < 8; i++) {
#pragma unroll
        for (int j = 0; j < 8; j += 4) {
            const int y = i % 4 + (i / 4) * 16, x = (j / 4) * 16;
            float* dest = out + (r + y) * n + c + x;
            if (end == n) {
                *(float4*)dest = make_float4(-sum[i][j], -sum[i][j + 1], -sum[i][j + 2],
                                             -sum[i][j + 3]);
                if (bi != bj)
                    *(float4*)(out + (c + y) * n + r + x) =
                        make_float4(-sum[j][i], -sum[j + 1][i], -sum[j + 2][i], -sum[j + 3][i]);
            } else {
                *(float4*)dest = make_float4(sum[i][j], sum[i][j + 1], sum[i][j + 2], sum[i][j + 3]);
            }
        }
    }
}
