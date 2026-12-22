// Dense *design* NNLS for small parametric light models. Each batch member
// has its own augmented A and b. The last column of the tableau is the RHS.
constexpr int strip = 128;
constexpr int threads = 128;

// Compute the upper triangle of [A b]'[A b] in short FP32 strips. Do not
// round the sum over strips to FP32: small pivots are differences of sums.
template<int W>
__device__ void gram(const float *A, const float *b, float *partial, int m, int n) {
    const int t = threadIdx.x, k = blockIdx.z, chunk = blockIdx.y;
    const int tiles = (n + W) / W;
    const int row = blockIdx.x / tiles, col = blockIdx.x % tiles;
    if (row > col) return;
    __shared__ float lhs[16][W], rhs[16][W];
    constexpr int R = W / 8;
    float acc[R][R] = {};
    const int y = t / 8, x = t % 8;
    for (int h = 0; h < strip; h += 16) {
        #pragma unroll
        for (int i = t; i < 16*W; i += 64) {
            int u = i/W, j = i%W, a = row*W+j, c = col*W+j;
            int l = chunk*strip + h + u;
            float z = l < m && (a == n || c == n) ? b[k*m+l] : 0;
            lhs[u][j] = l < m && a < n ? A[(k*m+l)*n+a] : (a == n ? z : 0);
            rhs[u][j] = l < m && c < n ? A[(k*m+l)*n+c] : (c == n ? z : 0);
        }
        __syncthreads();
        // Reset the FP32 dot product every 16 rows. A single long dot can
        // lose the small diagonal stabilizer for overlapping narrow bases.
        float tile[R][R] = {};
        #pragma unroll
        for (int u = 0; u < 16; u++) {
            #pragma unroll
            for (int i = 0; i < R; i++) {
                #pragma unroll
                for (int j = 0; j < R; j++)
                    tile[i][j] += lhs[u][y+8*i] * rhs[u][x+8*j];
            }
        }
        #pragma unroll
        for (int i = 0; i < R; i++) {
            #pragma unroll
            for (int j = 0; j < R; j++) acc[i][j] += tile[i][j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < R; i++) {
        #pragma unroll
        for (int j = 0; j < R; j++) {
            int a = W*row+y+8*i, c = W*col+x+8*j;
            if (a < n && c <= n)
                partial[((k*gridDim.y+chunk)*n+a)*(n+1)+c] = acc[i][j];
        }
    }
}

#define GRAM(W) extern "C" __global__ void gram##W(                         \
    const float *A, const float *b, float *partial, int m, int n) {         \
    gram<W>(A, b, partial, m, n);                                           \
}
GRAM(32)
GRAM(64)

// A principal pivot exchanges a coefficient and its dual variable. The RHS
// holds x on the free set and -gradient elsewhere. The free/free block is
// the inverse needed for the implicit derivative. Never invert a rounded
// full Gram matrix, or iterate on the CPU.
template<int fixed>
__device__ void solve(const float *partial, int chunks, float *x, float *inv,
                      double *work, int count, double ridge) {
    const int n = fixed ? fixed : count, k = blockIdx.x, t = threadIdx.x, s = n+1;
    extern __shared__ double data[];
    double *T = n <= 64 ? data : work + k*n*s;
    __shared__ double row[129], col[128], scale[128], best[128], feasible[128];
    __shared__ int active[128], idx[128], p;
    __shared__ double tol;
    int bad = 0;
    for (int i = t; i < n*s; i += threads) {
        int a = i/s, b = i%s, ix = min(a,b)*s+max(a,b);
        double v = 0;
        for (int j = 0; j < chunks; j++) v += partial[(k*chunks+j)*n*s+ix];
        bad |= !isfinite(v);
        T[i] = a == b ? v*(1+ridge) : v;
        if (a == b) scale[a] = sqrt(v);
    }
    if (t < n) { active[t] = 0; feasible[t] = 0; }
    bool failed = __syncthreads_or(bad);
    for (int step = 0; !failed; step++) {
        double v = 0, b = 0;
        if (t < n) {
            b = T[t*s+n];
            if (active[t]) v = b < 0 ? 1e300 : 0;
            else if (scale[t] > 0) v = b/scale[t];
        }
        int id = t;
        #pragma unroll
        for (int d = 16; d; d /= 2) {
            double w = __shfl_down_sync(0xffffffff, v, d);
            int j = __shfl_down_sync(0xffffffff, id, d);
            if (w > v) { v = w; id = j; }
        }
        if (t%32 == 0) { best[t/32] = v; idx[t/32] = id; }
        __syncthreads();
        if (t == 0) {
            for (int i = 1; i < 4; i++) {
                if (best[i] > best[0]) { best[0] = best[i]; idx[0] = idx[i]; }
            }
            // Relative to the largest initial normalized positive projection.
            if (!step) tol = 1e-10 * fmax(0., best[0]);
            p = best[0] > tol ? idx[0] : -1;
        }
        __syncthreads();
        if (p < 0) break;
        if (best[0] == 1e300) {
            // Lawson-Hanson ratio test: move only to the first blocking face.
            double f = t < n ? feasible[t] : 0;
            __syncthreads();
            best[t] = t < n && active[t] && b < 0 ? f/(f-b) : 2.;
            idx[t] = t;
            __syncthreads();
            for (int d = 64; d; d /= 2) {
                if (t < d && best[t+d] < best[t]) {
                    best[t] = best[t+d]; idx[t] = idx[t+d];
                }
                __syncthreads();
            }
            if (!t) p = idx[0];
            if (t < n && active[t]) feasible[t] = fmax(0., f+best[0]*(b-f));
        } else if (t < n) feasible[t] = active[t] ? b : 0.;
        __syncthreads();
        if (t < n) { col[t] = T[t*s+p]; row[t] = T[p*s+t]; }
        if (!t) { row[n] = T[p*s+n]; active[p] ^= 1; feasible[p] = 0; }
        __syncthreads();
        if (!(col[p] > 0) || step >= 6*n+7) { failed = true; break; }
        double u = 1./col[p];
        #pragma unroll 4
        for (int i = t; i < n*s; i += threads) {
            int a = i/s, b = i%s;
            if (a == p) T[i] = b == p ? u : row[b]*u;
            else T[i] = b == p ? -col[a]*u : T[i]-col[a]*u*row[b];
        }
        __syncthreads();
    }
    if (t < n) {
        float value = active[t] ? T[t*s+n] : 0.;
        x[k*n+t] = failed || !isfinite(value) || value < 0 ? __int_as_float(0x7fc00000) : value;
    }
    for (int i = t; i < n*n; i += threads) {
        int a = i/n, b = i%n;
        inv[k*n*n+i] = !failed && active[a] && active[b] ? T[a*s+b] : 0.;
    }
}

#define PIVOT(N) extern "C" __global__ void pivot##N(                         \
    const float *g, int chunks, float *x, float *inv, double *work, int n,    \
    double ridge) { solve<N>(g, chunks, x, inv, work, n, ridge); }
PIVOT(0)
PIVOT(40)
PIVOT(60)
PIVOT(80)
PIVOT(120)
