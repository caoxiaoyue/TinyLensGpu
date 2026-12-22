// Signed tangential source pivots. Only a working-set prediction.
// The full coupled residual and the original light cone are solved separately.
constexpr int CAP = 128, BLOCK = 384, STRIDE = CAP + 2;

__device__ __forceinline__ bool violates(float v, float tau, bool flipped) {
    return tau != 0.f && v < -1.e-5f * (((tau < 0) ^ flipped) ? 1.f / fabsf(tau) : fabsf(tau));
}

// Gaussian elimination for a symmetric quasi-definite principal block.
// At step k the first k rows give solved coordinates in terms of
// unevaluated columns. Only the unswept triangle supplies pivot columns.
template <int W>
__device__ __forceinline__ void compactSolve(const float *__restrict__ H, const float *__restrict__ rhs,
                                             int n, int count, int *ids, float *u, float *face_matrix, float *b) {
    const int t = threadIdx.x;
    int row = t % W, group = t / W;
    constexpr int NG = BLOCK / W;
    const int id = ids[row];
    if (row < count) {
        for (int col = group; col < count; col += NG)
            face_matrix[col * W + row] = H[ids[col] * n + id];
        if (!group)
            b[row] = -rhs[id];
    }
    __syncthreads();
    for (int k = 0; k < count; k++) {
        if (row < count) {
            const float *c = face_matrix + k * W;
            float d = 1.f / c[k];
            float coeff = c[row] * d;
            float *v = b + (k & 1) * W;
            if (!group)
                v[W * (1 - 2 * (k & 1)) + row] = (row == k ? v[k] * d : fmaf(-coeff, v[k], v[row]));
            for (int j = k + 1 + group; j < count; j += NG)
                face_matrix[j * W + row] = (row == k ? c[j] * d : fmaf(-coeff, c[j], face_matrix[j * W + row]));
        }
        __syncthreads();
    }
    if (t < count)
        u[id] = b[(count & 1) * W + t];
}

extern "C" __global__ void compactSolveFaces(const float *__restrict__ H, const float *__restrict__ rhs,
                                             const float *__restrict__ scales, int n, int round, int *jobs,
                                             int *meta, float *y, float *u) {
    int b = blockIdx.x, t = threadIdx.x, warp = t / 32, lane = t % 32;
    H += b * n * n;
    rhs += b * n;
    scales += b * n;
    jobs += b * n;
    meta += b * STRIDE;
    u += b * n;
    y += b * n;
    if (round && meta[0] < 0)
        return;
    __shared__ int totals[BLOCK / 32 + 1], ids[CAP], dirty, count, first;
    __shared__ float q[CAP * 2];
    extern __shared__ float face_matrix[];
    if (t == 0) {
        dirty = 0;
        count = 0;
        first = n;
        meta[1] = round;
    }
    if (t < CAP) {
        ids[t] = 0;
        if (!round)
            meta[2 + t] = 0;
    }
    __syncthreads();
    if (round >= 7) {
        for (int i = t; i < n; i += BLOCK)
            if (jobs[i] & 2)
                atomicMin(&first, i);
        __syncthreads();
    }
    for (int offset = 0; offset < n; offset += BLOCK) {
        const int i = offset + t;
        int state = 0;
        if (i < n) {
            if (!round) {
                y[i] = rhs[i];
                u[i] = 0.f;
                jobs[i] = state = violates(rhs[i], scales[i], false) ? 3 : 0;
            } else {
                state = jobs[i];
                if (round >= 7 && (state & 2) && i != first) {
                    state = (state ^ 1) & 1;
                    jobs[i] = state;
                }
            }
        }
        unsigned bits = __ballot_sync(0xffffffffu, state & 1);
        unsigned change = __ballot_sync(0xffffffffu, state & 2);
        if (!lane) {
            totals[warp] = __popc(bits);
            if (change)
                atomicOr(&dirty, 1);
        }
        __syncthreads();
        if (!t) {
            int x = count;
            for (int j = 0; j < BLOCK / 32; j++) {
                int w = totals[j];
                totals[j] = x;
                x += w;
            }
            count = x;
        }
        __syncthreads();
        if (state & 1) {
            const int j = totals[warp] + __popc(bits & ((1u << lane) - 1u));
            if (j < CAP)
                ids[j] = i;
            else {
                jobs[i] = 0;
                u[i] = 0.f;
            }
        } else if (i < n && round)
            u[i] = 0.f;
        __syncthreads();
    }
    const int nc = min(count, CAP);
    if (!dirty) {
        if (!t)
            meta[0] = -1;
        return;
    }
    if (t < nc)
        meta[2 + t] = ids[t];
    if (!t) {
        meta[0] = nc;
        meta[1] = round + 1;
    }
    if (nc <= 32)
        compactSolve<32>(H, rhs, n, nc, ids, u, face_matrix, q);
    else if (nc <= 64)
        compactSolve<64>(H, rhs, n, nc, ids, u, face_matrix, q);
    else if (nc <= 96)
        compactSolve<96>(H, rhs, n, nc, ids, u, face_matrix, q);
    else
        compactSolve<128>(H, rhs, n, nc, ids, u, face_matrix, q);
}

extern "C" __global__ void compactAssess(const float *__restrict__ H, const float *__restrict__ rhs,
                                         const float *__restrict__ scales, int n,
                                         const float *__restrict__ u, const int *__restrict__ meta,
                                         float *y, int *jobs) {
    const int b = blockIdx.y, t = threadIdx.x;
    meta += b * STRIDE;
    int nc = meta[0];
    if (nc < 0)
        return;
    H += b * n * n;
    rhs += b * n;
    scales += b * n;
    u += b * n;
    y += b * n;
    jobs += b * n;
    const int row = blockIdx.x * 32 + (t & 31), w = t / 32;
    float z = 0;
    if (row < n) {
        for (int k = w; k < nc; k += 8) {
            int j = meta[2 + k];
            z = fmaf(H[j * n + row], u[j], z);
        }
    }
    __shared__ float part[256];
    part[t] = z;
    __syncthreads();
    if (!w && row < n) {
#pragma unroll
        for (int j = 1; j < 8; j++)
            z += part[j * 32 + t];
        float value = rhs[row] + z;
        y[row] = value;
        int changed = jobs[row] & 1;
        float tau = scales[row];
        bool bad = violates(changed ? (tau < 0 ? -u[row] : u[row]) : value, tau, changed);
        jobs[row] = (changed ^ int(bad)) + (int(bad) << 1);
    }
}
