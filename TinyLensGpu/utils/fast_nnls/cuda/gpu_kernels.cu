// Experimental float32 symmetric block sweep. Compiled with NVRTC.
// Row-major, batch-major. All sizes passed here are padded to a multiple of 32.
// Store only the lower blocks during elimination, then mirror on the last step.
constexpr int B = 32;

// One warp inverts the Cholesky factor of a diagonal block in registers.
// At step k, unprocessed entries hold the current Schur complement.
// The earlier rows of column k hold -inv(L^T) before the final sign change.
extern "C" __global__ void pivot32(const float* a, float* __restrict__ panels,
                                   float* __restrict__ diag, int n, int k, float* out, int pair) {
    const int b = blockIdx.x, r = threadIdx.x;
    a += b * n * n + k * (n + 1);
    float* inv = panels + (b * (n + B) + n) * B;
    bool chol = pair && (b & 1);
    float v[B];
#pragma unroll
    for (int j = 0; j < B; j++) v[j] = a[r * n + j];
#pragma unroll
    for (int t = 0; t < B; t++) {
        const float base = __shfl_sync(0xffffffff, v[t], t);
        const float root = __fsqrt_rn(base);
        const float s = __fdiv_rn(1.f, root);
        const float w = (r == t ? -1.0f : v[t]) * s;
        if (r == t) diag[b * n + k + t] = root;
        v[t] = (chol && pair == 1) ? (r == t ? s : w) : (r <= t ? -w : 0.f);
        if (chol && pair == 2 && r < t) out[b * n * n + (k + r) * n + k + t] = -w;
        if (chol && r >= t) out[b * n * n + (k + r) * n + k + t] = (r == t ? root : w);
#pragma unroll
        for (int j = t + 1; j < B; j++) {
            float q = __shfl_sync(0xffffffff, w, j);
            v[j] = fmaf(-w, q, r == t ? 0.f : v[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < B; j++) inv[j * B + r] = v[j];  // J^T
}

// Compute each P_i = A_ik J (P_k = -J), J = inv(chol(A_kk)^T).
extern "C" __global__ void panel32(const float* a, float* __restrict__ panels, int n, int k,
                                   float* out, int pair) {
    const int b = blockIdx.y, bi = blockIdx.x * B, tid = threadIdx.x;
    bool chol = pair && (b & 1);
    if (chol && pair == 1 && bi <= k) return;
    const int x = tid % 16, y = tid / 16;
    a += b * n * n;
    float* p = panels + b * (n + B) * B;
    const float* jt = p + n * B;
    __shared__ float sj[B][B + 1], sh[B][B + 1];
    if (chol && bi > k) {
        const int lane = tid % 32, row = bi + tid / 32;
        float vals[8];
#pragma unroll
        for (int r = 0; r < 8; r++) vals[r] = a[(row + 4 * r) * n + k + lane];
#pragma unroll
        for (int t = 0; t < 32; t++) {
            float coeff = jt[t * B + lane];
            if (pair == 2 && lane > t) coeff = out[b * n * n + (k + lane) * n + k + t];
#pragma unroll
            for (int r = 0; r < 8; r++) {
                float q = __shfl_sync(0xffffffff, vals[r] * coeff, t);
                if (lane > t) vals[r] = fmaf(-q, coeff, vals[r]);
                if (lane == t) vals[r] = q;
            }
        }
#pragma unroll
        for (int r = 0; r < 8; r++) {
            p[(row + 4 * r) * B + lane] = vals[r];
            out[b * n * n + (row + 4 * r) * n + k + lane] = vals[r];
        }
        return;
    }
#pragma unroll
    for (int i = tid; i < B * B; i += 128) {
        int r = i / B, c = i % B;
        sj[c][r] = jt[i];
        if (bi > k || (chol && bi < k)) sh[c][r] = a[(bi + r) * n + k + c];
        if (!chol && bi < k) sh[r][c] = a[(k + r) * n + bi + c];
    }
    __syncthreads();
    if (bi == k) {
#pragma unroll
        for (int i = tid; i < B * B; i += 128)
            p[bi * B + i] = chol ? sj[i / B][i % B] : -sj[i / B][i % B];
        return;
    }
    float vals[4][2] = {};
#pragma unroll
    for (int j = 0; j < B; j++) {
#pragma unroll
        for (int r = 0; r < 4; r++)
#pragma unroll
            for (int c = 0; c < 2; c++)
                vals[r][c] = fmaf(sh[j][y + r * 8], sj[j][x + c * 16], vals[r][c]);
    }
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int c = 0; c < 2; c++) {
            p[(bi + y + r * 8) * B + x + c * 16] = vals[r][c];
            if (chol) out[b * n * n + (bi + y + r * 8) * n + k + x + c * 16] = vals[r][c];
        }
}

// C <- C - P P^T with old pivot row/column cleared. Symmetric square tiles.
extern "C" __global__ void sweep32(const float* a, float* out, const float* __restrict__ panels,
                                   int n, int k, int pair) {
    int id = blockIdx.x;
    int ii = (int)((sqrtf(float(8 * id + 1)) - 1.f) * .5f), jj = id - ii * (ii + 1) / 2;
    int bi = ii * B, bj = jj * B;
    const int b = blockIdx.y, tid = threadIdx.x;
    // In paired mode 2, the top-right tile Y_ij stores the partial
    // forward-substitution RHS for the transposed inverse factor.
    // Y_ij <- Y_ij - inv(L)^T_ik L_jk^T for i <= k < j.
    if (pair && (b & 1)) {
        if (pair == 1 && bj <= k) return;
        if (bi <= k) return;
        if (bj <= k) {
            int tmp = bi;
            bi = bj;
            bj = tmp;
        }
    }
    const float* p = panels + b * (n + B) * B;
    a += b * n * n;
    out += b * n * n;
    const int x = tid % 8, y = tid / 8;
    __shared__ float u[B][B + 1], v[B][B + 1];
#pragma unroll
    for (int i = tid; i < B * B; i += 64) {
        u[i % B][i / B] = p[bi * B + i];
        v[i % B][i / B] = p[bj * B + i];
    }
    float a0[4][4] = {};
    __syncthreads();
#pragma unroll
    for (int l = 0; l < B; l++) {
        float q[4];
#pragma unroll
        for (int j = 0; j < 4; j++) q[j] = v[l][4 * x + j];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float z = -u[l][y + i * 8];
#pragma unroll
            for (int j = 0; j < 4; j++) a0[i][j] = fmaf(z, q[j], a0[i][j]);
        }
    }
    if (bi != k && bj != k) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float4 t = *(const float4*)(a + (bi + y + i * 8) * n + bj + 4 * x);
            a0[i][0] += t.x;
            a0[i][1] += t.y;
            a0[i][2] += t.z;
            a0[i][3] += t.w;
        }
    }
    bool last = k == n - B;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float* tgt = out + (bi + y + i * 8) * n + bj + 4 * x;
        if (last) {
            *(float4*)tgt = make_float4(-a0[i][0], -a0[i][1], -a0[i][2], -a0[i][3]);
            if (bi != bj) {
#pragma unroll
                for (int j = 0; j < 4; j++) out[(bj + 4 * x + j) * n + bi + y + i * 8] = -a0[i][j];
            }
        } else {
            *(float4*)tgt = make_float4(a0[i][0], a0[i][1], a0[i][2], a0[i][3]);
        }
    }
}

// The expensive residual check is performed only between blocks of cheap
// iterations. Double accumulation controls cancellation even at weak lambda.
extern "C" __global__ void residual64(const float* __restrict__ a, const float* __restrict__ x,
                                      const float* __restrict__ b, float* __restrict__ r, int n) {
    const int row = blockIdx.x, s = blockIdx.y * n;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ double sums[4];
    double acc = 0;
    for (int k = threadIdx.x; k < n; k += 128)
        acc += double(a[(s + row) * n + k]) * double(x[s + k]);
#pragma unroll
    for (int i = 16; i > 0; i /= 2) acc += __shfl_down_sync(0xffffffff, acc, i);
    if (lane == 0) sums[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0)
        r[s + row] = (float)(double(b[s + row]) - ((sums[0] + sums[1]) + (sums[2] + sums[3])));
}

// Compensated FP32 dot product. Explicit rounding prevents contraction of
// TwoSum. The product error uses a single FMA. No double operations here.
__device__ __forceinline__ float2 add_pair(float2 a, float2 b) {
    const float s = __fadd_rn(a.x, b.x);
    const float v = __fsub_rn(s, a.x);
    const float t = __fadd_rn(__fsub_rn(a.x, __fsub_rn(s, v)), __fsub_rn(b.x, v));
    return make_float2(s, __fadd_rn(t, __fadd_rn(a.y, b.y)));
}

extern "C" __global__ void residual32(const float* __restrict__ a, const float* __restrict__ x,
                                     const float* __restrict__ b, float* __restrict__ r, int n) {
    const int i = blockIdx.y * n + blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31;
    __shared__ float2 sums[4];
    float2 v = make_float2(0.f, 0.f);
    for (int k = tid; k < n; k += 128) {
        const float h = a[i * n + k], y = x[blockIdx.y * n + k];
        const float p = __fmul_rn(h, y);
        v = add_pair(v, make_float2(p, __fmaf_rn(h, y, -p)));
    }
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) {
        const float hi = __shfl_down_sync(0xffffffff, v.x, offset);
        const float lo = __shfl_down_sync(0xffffffff, v.y, offset);
        v = add_pair(v, make_float2(hi, lo));
    }
    if (!lane) sums[tid >> 5] = v;
    __syncthreads();
    if (!tid) {
        float2 s = add_pair(add_pair(sums[0], sums[1]), add_pair(sums[2], sums[3]));
        r[i] = __fsub_rn(__fsub_rn(b[i], s.x), s.y);
    }
}

// Solve Ly=r for a single right hand side per proposal, L row-major lower.
// Use a warp for the diagonal tile and all warps for trailing row updates.
extern "C" __global__ void forward32(const float* __restrict__ l, const float* __restrict__ r,
                                     float* __restrict__ y, int n) {
    __shared__ float tile[32][33];
    extern __shared__ float v[];
    const int s = blockIdx.x * n, tid = threadIdx.x, lane = tid % 32, w = tid / 32;
    l += s * n;
    for (int i = tid; i < n; i += blockDim.x) v[i] = r[s + i];
    for (int k = 0; k < n; k += 32) {
        for (int i = tid; i < 1024; i += blockDim.x) {
            const int row = k + i / 32;
            float t = (row < n && k + lane < n) ? l[row * n + k + lane] : 0.f;
            if (i / 32 == lane) t = (row < n) ? __fdiv_rn(1.f, t) : 1.f;
            tile[i / 32][lane] = t;
        }
        __syncthreads();
        if (!w) {
            float z = k + lane < n ? v[k + lane] : 0.f;
#pragma unroll
            for (int j = 0; j < 32; j++) {
                float c = tile[lane][j];
                float value = __shfl_sync(0xffffffff, z * c, j);
                if (lane > j) z = fmaf(-value, c, z);
                if (lane == j) z = value;
            }
            if (k + lane < n) v[k + lane] = z;
        }
        __syncthreads();
        if (k + 32 < n) {
            float s0 = v[k + lane];
            for (int i = k + 32 + w; i < n; i += blockDim.x / 32) {
                float u = l[i * n + k + lane] * s0;
#pragma unroll
                for (int step = 16; step > 0; step /= 2) u += __shfl_down_sync(0xffffffff, u, step);
                if (!lane) v[i] -= u;
            }
        }
    }
    for (int i = tid; i < n; i += blockDim.x) y[s + i] = v[i];
}

// One warp per row. Ping-pong y (reflected/extrapolated vector) and x
// (displacement/projected iterate). Each kernel on the same stream completes
// before the next reads its output. No block-to-block barrier inside a kernel.
template <int Width>
__device__ __forceinline__ float matvec(const float* a, const float* y, int n, int lane) {
    float sum0 = 0.f, sum1 = 0.f, sum2 = 0.f, sum3 = 0.f;
    if (Width == 4) {
        const float4* u = (const float4*)a;
        const float4* v = (const float4*)y;
#pragma unroll 4
        for (int j = lane; j < n / 4; j += 32) {
            const float4 aa = u[j], bb = v[j];
            sum0 = fmaf(aa.x, bb.x, sum0);
            sum1 = fmaf(aa.y, bb.y, sum1);
            sum2 = fmaf(aa.z, bb.z, sum2);
            sum3 = fmaf(aa.w, bb.w, sum3);
        }
    } else {
#pragma unroll 4
        for (int j = lane; j < n; j += 32) sum0 = fmaf(a[j], y[j], sum0);
    }
    float sum = (sum0 + sum1) + (sum2 + sum3);
#pragma unroll
    for (int s = 16; s; s >>= 1) sum += __shfl_down_sync(0xffffffff, sum, s);
    return sum;
}
extern "C" __global__ void evolve32(const float* __restrict__ a, const float* __restrict__ b,
                                    const float* __restrict__ v, float* state, int n, int k,
                                    int mode, float relax) {
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= n) return;
    const int i = blockIdx.y * n + r;
    const int lane = threadIdx.x % 32;
    float* xout = state + 4 * blockIdx.y * n + 2 * (k & 1) * n;
    const float* x = state + 4 * blockIdx.y * n + 2 * ((k & 1) ^ 1) * n;
    const float* y = x + n;
    float mv = 0.f;
    if (k) mv = n % 4 == 0 ? matvec<4>(a + i * n, y, n, lane) : matvec<1>(a + i * n, y, n, lane);
    if (lane == 0) {
        const float prev = k ? x[r] : 0.f;
        const float z = k ? y[r] : 0.f;
        float step, t;
        if (mode) {
            step = fmaxf(0.f, fmaf(v[i], b[i] - mv, z));
            t = fmaf(relax, step - prev, step);
        } else {
            float p = fmaxf(v[i], 0.f);
            float m = fminf(v[i], 0.f);
            float pos = fmaxf(prev + m, -p);
            step = fmaf(relax, (b[i] + mv) - pos, prev);
            t = 2.f * fmaxf(step + m, -p) - step;
        }
        xout[r] = step;
        xout[n + r] = t;
    }
}

// Symmetric product X X^T for rectangular X, optionally upper triangular.
// Compute a lower tile and mirror its transpose. For T=L^-T the dot
// product only needs columns k >= max(i,j). Skip earlier whole tiles.
// n is padded to a multiple of 4 for float4, k to a multiple of 8.
// Each 64x64 or 128x128 tile holds eight columns of X at a time.
template <int M>
__device__ __forceinline__ void syrk32(const float* __restrict__ x, float* out,
                                       int n, int k, int triangular) {
    const int tid = threadIdx.x;
    const int ii = int((sqrtf(float(8 * blockIdx.x + 1)) - 1.f) * 0.5f);
    const int jj = int(blockIdx.x) - ii * (ii + 1) / 2;
    const int bi = ii * M, bj = jj * M;
    const int b = blockIdx.y;
    x += b * n * k;
    out += b * n * n;
    // Adjacent groups of 8 lanes read distinct 128-bit column groups.
    const int tx = tid % 8 + ((tid / 32) % (M / 64)) * 8;
    const int ty = (tid / 8 % 4) + tid / (4 * (M / 8)) * 4;
    const int si = 4 * ty, sj = 4 * tx;
    __shared__ float u[8][M + 4], v[8][M + 4];
    float acc[8][8] = {};
    for (int start = triangular ? bi : 0; start < k; start += 8) {
#pragma unroll
        for (int idx = tid; idx < 2 * M; idx += M * M / 64) {
            const int r = idx / 2, t = 4 * (idx % 2);
            float4 a = make_float4(0, 0, 0, 0), c = a;
            if (bi + r < n)
                a = *(const float4*)(x + (bi + r) * k + start + t);
            if (bj + r < n)
                c = *(const float4*)(x + (bj + r) * k + start + t);
            u[t][r] = a.x; u[t + 1][r] = a.y; u[t + 2][r] = a.z; u[t + 3][r] = a.w;
            v[t][r] = c.x; v[t + 1][r] = c.y; v[t + 2][r] = c.z; v[t + 3][r] = c.w;
        }
        __syncthreads();
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            float a[8], c[8];
#pragma unroll
            for (int d = 0; d < 8; d++) {
                a[d] = u[l][si + (d / 4) * (M / 2) + d % 4];
                c[d] = v[l][sj + (d / 4) * (M / 2) + d % 4];
            }
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++)
                    acc[i][j] = fmaf(a[i], c[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int row = bi + si + (i / 4) * (M / 2) + i % 4;
        int col = bj + sj + (i / 4) * (M / 2) + i % 4;
#pragma unroll
        for (int j = 0; j < 8; j += 4) {
            int right = bj + sj + (j / 4) * (M / 2);
            int left = bi + si + (j / 4) * (M / 2);
            if (row < n && right < n)
                *(float4*)(out + row * n + right) =
                    make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
            if (bi != bj && col < n && left < n)
                *(float4*)(out + col * n + left) =
                    make_float4(acc[j][i], acc[j + 1][i], acc[j + 2][i], acc[j + 3][i]);
        }
    }
}
extern "C" __global__ void gram64(const float* x, float* out, int n, int k, int triangular) {
    syrk32<64>(x, out, n, k, triangular);
}
extern "C" __global__ void gram128(const float* x, float* out, int n, int k, int triangular) {
    syrk32<128>(x, out, n, k, triangular);
}
