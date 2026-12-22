// One small nonnegative QP per CTA. The symmetric sweep stores -K_FF^-1
// and the restricted minimizer on F, and the reduced cost on the complement.
// Only a single pivot is added/removed at a time. Intermediate points used by
// the ratio test are feasible. Entries are never pruned on a column norm.
__device__ __forceinline__ void best(double &val, int &idx) {
#pragma unroll
    for (int k = 16; k; k >>= 1) {
        double v = __shfl_down_sync(0xffffffffu, val, k);
        int i = __shfl_down_sync(0xffffffffu, idx, k);
        if (v > val || (v == val && i < idx)) {
            val = v;
            idx = i;
        }
    }
}
extern "C" __global__ void noise64(const float *l, const float *sigma, double *u, int n, int p,
                                   const float *lo) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (i < n * p) {
        int k = b * n * p + i;
        u[k] = (double(l[k]) + (lo ? double(lo[k]) : 0.)) / double(sigma[b * p + i % p]);
    }
}
extern "C" __global__ void gramL(const double *l, double *hh, int n, int p, float damp) {
    const int tid = threadIdx.x, id = blockIdx.x, b = blockIdx.y;
    int i = int((sqrtf(float(8 * id + 1)) - 1.f) * .5f), j = id - i * (i + 1) / 2;
    l += b * n * p;
    double a = 0, b0 = 0;
    for (int k = tid; k < p; k += 2 * blockDim.x) {
        a = fma(l[i * p + k], l[j * p + k], a);
        if (k + blockDim.x < p)
            b0 = fma(l[i * p + k + blockDim.x], l[j * p + k + blockDim.x], b0);
    }
    a += b0;
    __shared__ double s[8];
    int lane = tid % 32, warp = tid / 32;
    for (int k = 16; k; k /= 2)
        a += __shfl_down_sync(0xffffffffu, a, k);
    if (!lane)
        s[warp] = a;
    __syncthreads();
    if (!warp) {
        double z = lane < 8 ? s[lane] : 0.;
        for (int k = 4; k; k /= 2)
            z += __shfl_down_sync(0xffffffffu, z, k);
        if (!lane) {
            double v = z + (i == j ? double(damp) : 0.);
            hh[(b * n + i) * n + j] = v;
            hh[(b * n + j) * n + i] = v;
        }
    }
}
extern "C" __global__ void cholL(const double *hh, double *inv, float *R, int n) {
    int t = threadIdx.x, b = blockIdx.x;
    int N = n * n;
    extern __shared__ double h[];
    __shared__ double u[64], root, ir;
    hh += b * N;
    inv += b * N;
    R += 4 * b * N;
    for (int i = t; i < N; i += blockDim.x)
        h[i] = hh[i];
    __syncthreads();
    for (int k = 0; k < n; k++) {
        if (!t) {
            root = sqrt(h[k * n + k]);
            ir = 1. / root;
        }
        __syncthreads();
        if (t < n) {
            double w = (t == k ? -ir : h[t * n + k] * ir);
            u[t] = w;
            double ti = t <= k ? -w : 0.;
            inv[t * n + k] = ti;
            R[2 * N + t * n + k] = float(ti);
            R[3 * N + t * n + k] = float(ti - double(float(ti)));
            double r = t < k ? 0. : (t == k ? root : w);
            R[k * n + t] = float(r);
            R[N + k * n + t] = float(r - double(float(r)));
        }
        __syncthreads();
        int span = n - k - 1;
        for (int l = t; l < n * span; l += blockDim.x) {
            int i = l / span, j = k + 1 + l - i * span;
            if (i <= k || i >= j)
                h[i * n + j] = fma(-u[i], u[j], i == k ? 0. : h[i * n + j]);
        }
        __syncthreads();
    }
}
extern "C" __global__ void whitenL(const double *a, const double *inv, float *q, int n, int p) {
    int j = blockIdx.x % n, x = (blockIdx.x / n) * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (x >= p)
        return;
    a += b * n * p + x;
    inv += b * n * n + j;
    double s = 0, t = 0;
    for (int i = 0; i <= j; i += 2) {
        s = fma(a[i * p], inv[i * n], s);
        if (i + 1 <= j)
            t = fma(a[(i + 1) * p], inv[(i + 1) * n], t);
    }
    q[(b * n + j) * p + x] = float(s + t);
}

// R is held as a pair of FP32 arrays so enabling FP64 for JAX is unnecessary.
// Assemble R^T P R and R^T h without forming the ill-conditioned full Gram.
__device__ __forceinline__ double hi_lo(const float *r, int n, int i) {
    return double(r[i]) + double(r[n * n + i]);
}
// 16 threads per product. Each matrix remains small enough for L1.
// Only the lower triangle of R^T P R is needed by the active-set code.
constexpr int RW = 16;
__device__ __forceinline__ double warp_dot(double s) {
#pragma unroll
    for (int i = RW / 2; i > 0; i /= 2)
        s += __shfl_down_sync(0xffffffffu, s, i, RW);
    return s;
}
extern "C" __global__ void rotate0(const float *R, const float *p, double *tmp, int n) {
    const int b = blockIdx.y, N = n * n, i = (blockIdx.x * blockDim.x + threadIdx.x) / RW;
    const int lane = threadIdx.x % RW, col = i % n, row = i / n;
    R += 4 * b * N;
    p += b * N;
    double s = 0.;
    if (i < N) {
#pragma unroll
        for (int k = lane; k < 64; k += RW)
            if (k <= col)
                s = fma(hi_lo(R, n, k * n + col), double(p[row * n + k]), s);
    }
    s = warp_dot(s);
    if (!lane && i < N)
        tmp[b * N + i] = s;
}
extern "C" __global__ void rotate1(const float *R, const double *tmp, const float *h, double *K,
                                   double *rhs, int n) {
    const int b = blockIdx.y, N = n * n, i = (blockIdx.x * blockDim.x + threadIdx.x) / RW;
    int lane = threadIdx.x % RW, M = n * (n + 1) / 2;
    R += 4 * b * N;
    tmp += b * N;
    h += b * n;
    int r = int((sqrtf(float(8 * i + 1)) - 1.f) * .5f), c = i - r * (r + 1) / 2;
    double sum = 0.;
    if (i < M) {
#pragma unroll
        for (int k = lane; k < 64; k += RW)
            if (k <= c)
                sum = fma(hi_lo(R, n, k * n + c), tmp[k * n + r], sum);
    } else if (i < M + n) {
        int j = i - M;
#pragma unroll
        for (int k = lane; k < 64; k += RW)
            if (k <= j)
                sum = fma(hi_lo(R, n, k * n + j), double(h[k]), sum);
    }
    sum = warp_dot(sum);
    if (!lane) {
        if (i < M)
            K[b * N + r * n + c] = sum;
        else if (i < M + n)
            rhs[b * n + i - M] = sum;
    }
}

template <int L>
__device__ __forceinline__ void tableau(const double *K, const double *rhs, const float *R,
                                        const float *hint, float *x, float *z, int *info, int n) {
    const int t = threadIdx.x, b = blockIdx.x, N = n * n;
    K += b * N;
    rhs += b * n;
    R += b * 4 * N;
    hint += b * n;
    x += b * n;
    z += b * 2 * n;
    extern __shared__ double mat[];
    __shared__ double col[64], mul[64], q[64], old[64], sc[64], ans[64], d, alpha, pass, tol;
    __shared__ int f[64], p, failed, nb, warm[64];
    if (t < n) {
        sc[t] = 1. / sqrt(K[t * n + t]);
        old[t] = 0.;
        f[t] = 0;
        q[t] = sc[t] * rhs[t];
    }
    if (t == 0)
        failed = 0;
    if (t < 32) {
        unsigned lo = __ballot_sync(0xffffffffu, t < n && hint[t] > 0.f);
        unsigned hi = __ballot_sync(0xffffffffu, t + 32 < n && hint[t + 32] > 0.f);
        unsigned mask = (1u << t) - 1;
        int count = __popc(lo);
        if ((lo >> t) & 1)
            warm[__popc(lo & mask)] = t;
        if ((hi >> t) & 1)
            warm[count + __popc(hi & mask)] = t + 32;
        if (!t)
            nb = count + __popc(hi);
    }
    __syncthreads();
    int row[L], jj[L], ix[L];
    double v[L];
#pragma unroll
    for (int l = 0; l < L; l++) {
        int i = t + l * 256, r = int((sqrtf(float(8 * i + 1)) - 1.f) * .5f), c = i - r * (r + 1) / 2;
        row[l] = r;
        jj[l] = c;
        ix[l] = r * n + c;
        if (r < n) {
            v[l] = K[ix[l]] * sc[r] * sc[c];
            mat[ix[l]] = v[l];
        }
    }
    if (t < 32) {
        int j = t;
        double s = t < n ? fabs(q[t]) : 0.;
        if (t + 32 < n)
            s = fmax(s, fabs(q[t + 32]));
        best(s, j);
        if (!t)
            tol = fmax(1.e-100, 1.5e-13 * s);
    }
    __syncthreads();
    if (t < n)
        old[t] = double(hint[t]) / sc[t];
    // Sweep the incoming passive columns first, in fixed index order.
    // A changed passive face costs only the pivots that add or drop a column.
    __syncthreads();
    int k = 0;
    for (; k < 8 * n + 16; k++) {
        if (k < nb) {
            if (t == 0) {
                int j = warm[k];
                p = j;
                double diag = mat[j * (n + 1)];
                if (!(diag > 0.) || !isfinite(diag)) {
                    failed = 1;
                    p = 99;
                }
                d = 1. / diag;
                pass = q[j];
            }
        } else if (t < 32) {
            int j = 99;
            double score = 0.;
            for (int i = t; i < n; i += 32) {
                double w = q[i], a = 0.;
                if (f[i] && w < 0.)
                    a = 1.e100 * (1. + (-w) / (old[i] - w));
                else if (!f[i] && w > tol)
                    a = w;
                if (a > score) {
                    score = a;
                    j = i;
                }
            }
            best(score, j);
            if (t == 0) {
                p = j;
                if (j < n) {
                    double diag = mat[j * (n + 1)];
                    if (!(f[j] ? diag < 0. : diag > 0.) || !isfinite(diag)) {
                        failed = 1;
                        p = 99;
                    }
                    d = 1. / diag;
                    pass = q[j];
                    alpha = f[j] ? old[j] / (old[j] - q[j]) : 1.;
                }
            }
        }
        __syncthreads();
        int u = p;
        if (u == 99)
            break;
        if (t < n) {
            double val = mat[max(t, u) * n + min(t, u)];
            col[t] = val;
            mul[t] = val * d;
            if (k >= nb)
                old[t] = f[t] ? fmax(0., old[t] + alpha * (q[t] - old[t])) : 0.;
            if (k >= nb && t == u)
                old[t] = 0.;
            q[t] = t == u ? pass * fabs(d) : fma(-mul[t], pass, q[t]);
            if (t == u)
                f[t] ^= 1;
        }
        __syncthreads();
#pragma unroll
        for (int l = 0; l < L; l++) {
            int r = row[l], c = jj[l];
            if (r < n) {
                double val = fma(-mul[r], col[c], v[l]);
                if (r == u)
                    val = c == u ? -d : col[c] * fabs(d);
                else if (c == u)
                    val = col[r] * fabs(d);
                v[l] = val;
                mat[ix[l]] = val;
            }
        }
        __syncthreads();
    }
    if (t < n) {
        x[t] = f[t] ? float(q[t] * sc[t]) : 0.f;
        ans[t] = double(x[t]);
        col[t] = f[t] ? 0. : fmax(0., -q[t] / sc[t]);
    }
    if (!t)
        info[b] = (failed || p != 99) ? -k - 1 : k;
    __syncthreads();
    if (t < n) {
        double s = 0.;
        for (int i = t; i < n; i++)
            s = fma(hi_lo(R, n, t * n + i), ans[i], s);
        z[t] = float(s);
        double w = 0.;
        for (int i = 0; i <= t; i++)
            w = fma(hi_lo(R + 2 * N, n, i * n + t), col[i], w);
        z[n + t] = float(w);
    }
}
#define DEFINE_TABLEAU(L)                                                                                  \
    extern "C" __global__ void active##L(const double *K, const double *rhs, const float *R,               \
                                         const float *hint, float *x, float *z, int *info, int n) {        \
        tableau<L>(K, rhs, R, hint, x, z, info, n);                                                        \
    }
DEFINE_TABLEAU(4)
DEFINE_TABLEAU(9)

// Compact the requested constraint set in the original pixel order.
// Unused slots carry index n. A dropped scatter leaves every other multiplier 0.
extern "C" __global__ void compactIds(const int *mask, int *ids, int n, int size) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int b = blockIdx.x;
    mask += b * n;
    ids += b * size;
    __shared__ int prefix[9];
    if (!tid)
        prefix[8] = 0;
    __syncthreads();
    for (int first = 0; first < n; first += 256) {
        const int i = first + tid;
        bool use = i < n && mask[i] != 0;
        unsigned bits = __ballot_sync(0xffffffffu, use);
        int start = prefix[8];
        if (!lane)
            prefix[warp] = __popc(bits);
        __syncthreads();
        if (!warp) {
            int x = lane < 8 ? prefix[lane] : 0, a = x;
#pragma unroll
            for (int k = 1; k < 8; k *= 2) {
                int t = __shfl_up_sync(0xffffffffu, x, k);
                if (lane >= k)
                    x += t;
            }
            if (lane < 8)
                prefix[lane] = start + x - a;
            if (lane == 7)
                prefix[8] = start + x;
        }
        __syncthreads();
        int pos = prefix[warp] + __popc(bits & ((1u << lane) - 1));
        if (use && pos < size)
            ids[pos] = i;
        __syncthreads();
    }
    for (int j = prefix[8] + tid; j < size; j += 256)
        ids[j] = n;
}
extern "C" __global__ void gatherG(const float *G, const float *V, const float *p, const int *ids, float *A,
                                   float *Z, int n, int m, int size, int pitch) {
    const int b = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    ids += b * size;
    int count = size * size;
    if (j < count) {
        int col = j % size, row = j / size;
        int r = ids[row], c = ids[col];
        A[b * count + j] = (r < n && c < n) ? G[(b * n + r) * n + c] : float(row == col);
    } else if (j - count < size * pitch) {
        j -= count;
        int col = j % pitch, row = j / pitch;
        int r = ids[row];
        float x = 0.f;
        if (r < n)
            x = col < m ? V[(b * n + r) * m + col] : (col == m ? p[b * n + r] : 0.f);
        Z[b * size * pitch + j] = x;
    }
}

// Evaluate the ORIGINAL energy with pairwise FP64 summation. Especially
// important far outside the posterior where O(1e5) terms differ by O(1e-2).
__device__ __forceinline__ double warp_sum64(double v) {
#pragma unroll
    for (int d = 16; d; d /= 2)
        v += __shfl_down_sync(0xffffffffu, v, d);
    return v;
}
extern "C" __global__ void scoreTerms(const float *design, const float *reg, const float *data,
                                      const float *noise, const float *x, double *terms, int n, int m,
                                      int p, const float *lo, const float *hi) {
    const int b = blockIdx.y, lane = threadIdx.x % 32, i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int q = n + m;
    x += b * q;
    if (i >= p + q)
        return;
    if (i >= p + n) {
        if (!lane)
            terms[b * (p + q) + i] = double(x[i - p]) * double(x[i - p]);
        return;
    }
    const int cols = n;
    const float *a = i < p ? design + (b * p + i) * n : reg + (b * n + i - p) * n;
    double v0 = 0., v1 = 0., v2 = 0., v3 = 0.;
    for (int j = lane; j < cols; j += 128) {
        v0 = fma(double(a[j]), double(x[j]), v0);
        if (j + 32 < cols)
            v1 = fma(double(a[j + 32]), double(x[j + 32]), v1);
        if (j + 64 < cols)
            v2 = fma(double(a[j + 64]), double(x[j + 64]), v2);
        if (j + 96 < cols)
            v3 = fma(double(a[j + 96]), double(x[j + 96]), v3);
    }
    // Keep the concatenated design's lane and accumulator order without copying it.
    if (i < p) {
        for (int j = (lane - n) & 31; j < m; j += 32) {
            double h = hi[(b * p + i) * m + j], z = x[n + j];
            switch (((n + j) >> 5) & 3) {
                case 0: v0 = fma(h, z, v0); break;
                case 1: v1 = fma(h, z, v1); break;
                case 2: v2 = fma(h, z, v2); break;
                case 3: v3 = fma(h, z, v3); break;
            }
        }
    }
    if (i < p && lo) {
        for (int j = lane; j < m; j += 32)
            v0 = fma(double(lo[(b * p + i) * m + j]), double(x[n + j]), v0);
    }
    double sum = warp_sum64((v0 + v1) + (v2 + v3));
    if (lane == 0) {
        double value;
        if (i < p) {
            double z = (double(data[b * p + i]) - sum) / double(noise[b * p + i]);
            value = z * z;
        } else
            value = sum * double(x[i - p]);
        terms[b * (p + q) + i] = value;
    }
}
extern "C" __global__ void scoreTotal(const double *terms, const float *scalars, float *out, int n, int m,
                                      int p) {
    const int b = blockIdx.x, tid = threadIdx.x, w = tid / 32, lane = tid % 32;
    __shared__ double tmp[3][8];
    terms += b * (p + n + m);
    scalars += 7 * b;
    out += 5 * b;
    double data = 0., src = 0., light = 0.;
    for (int i = tid; i < p; i += 256)
        data += terms[i];
    for (int i = tid; i < n; i += 256)
        src += terms[p + i];
    if (tid < m)
        light = terms[p + n + tid];
    data = warp_sum64(data);
    src = warp_sum64(src);
    light = warp_sum64(light);
    if (!lane) {
        tmp[0][w] = data;
        tmp[1][w] = src;
        tmp[2][w] = light;
    }
    __syncthreads();
    if (!w) {
        double de = .5 * warp_sum64(lane < 8 ? tmp[0][lane] : 0.);
        double sp = warp_sum64(lane < 8 ? tmp[1][lane] : 0.);
        double lp = warp_sum64(lane < 8 ? tmp[2][lane] : 0.);
        if (!lane) {
            double lam = scalars[0], log_lam = scalars[1], eps = scalars[2];
            // Only the score receives eps=0 for source-only evidence.
            double prior = .5 * (double(scalars[3]) + n * log_lam + (eps > 0. ? m * log(eps) : 0.));
            double ld = scalars[4], norm = double(scalars[5]) + double(scalars[6]);
            double pen = .5 * (lam * sp + eps * lp);
            double score = norm - de - pen + prior - ld;
            out[0] = float(score);
            out[1] = float(score - double(out[0]));
            out[2] = float(de);
            out[3] = float(pen);
            out[4] = float(prior);
        }
    }
}
