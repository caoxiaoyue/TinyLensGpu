// Deterministic compact PSF path, optional. No truncation by magnitude:
// a native coefficient or a PSF tile may be skipped only if exactly zero.

// One lane per (subpixel,corner). Duplicated boundary corners are legal.
// The earliest occurrence of a given source id integrates all 64 weights
// at this emitting pixel in a fixed order. No two writers share an address.
extern "C" __global__ void OrderedBin(const float *w, const int *idx, const int *groups,
                                      float *native, int e, int n) {
    __shared__ float weights[256];
    __shared__ int indices[256];
    const int tid = threadIdx.x, pixel = blockIdx.x * 4 + tid / 64, b = blockIdx.y;
    const int k = tid % 64;
    const int ray = pixel < e ? groups[16 * pixel + k / 4] : -1;
    const int i = (16 * e * b + ray) * 4 + k % 4;
    const bool valid = unsigned(ray) < unsigned(e * 16);
    const int col = valid ? idx[i] : -1;
    weights[tid] = valid ? w[i] : 0.f;
    indices[tid] = col;
    __syncthreads();
    if (unsigned(col) >= unsigned(n))
        return;
    const int base = tid - k;
    double acc = 0.;
#pragma unroll 8
    for (int j = 0; j < 64; ++j) {
        if (indices[base + j] == col) {
            if (j < k)
                return;
            acc = __dadd_rn(acc, double(weights[base + j]));
        }
    }
    native[(b * n + col) * e + pixel] = float(acc * 0.0625);
}

// Pack in increasing pixel order. Each of eight warps owns a disjoint
// interval of up to 512 inputs. A CTA-wide barrier separates all reads
// from the in-place rewrite of the value array. No fixed limit on nnz.
extern "C" __global__ void OrderedPack(float *native, int *ids, int e) {
    __shared__ int locations[4096], counts[8];
    __shared__ float local[4096];
    int index = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int span = 32 * ((e + 255) / 256), start = span * warp;
    int count = 0;
    for (int i = lane; i < span; i += 32) {
        int j = start + i;
        float weight = j < e ? native[index * e + j] : 0.f;
        unsigned live = __ballot_sync(0xffffffffu, weight != 0.f);
        int rank = __popc(live & ((1u << lane) - 1u));
        if (weight != 0.f) {
            locations[start + count + rank] = j;
            local[start + count + rank] = weight;
        }
        count += __popc(live);
    }
    if (!lane)
        counts[warp] = count;
    __syncthreads();
    int prefix = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        prefix += j < warp ? counts[j] : 0;
    for (int i = lane; i < count; i += 32) {
        ids[index * (e + 1) + prefix + i] = locations[start + i];
        native[index * e + prefix + i] = local[start + i];
    }
    if (threadIdx.x == 224)
        ids[index * (e + 1) + e] = prefix + count;
}

// Each warp computes 32 consecutive fitted pixels in one source column.
// The table selects exact nonempty tiles of the actual PSF operator.
// Shuffles transport both the tile location and its native coefficient.
extern "C" __global__ void OrderedPSF(const float *native, const int *ids, const int *tile,
                                      const float *coeff, float *out, int e, int d) {
    int lane = threadIdx.x % 32;
    int t = blockIdx.x * 8 + threadIdx.x / 32;
    int j = blockIdx.y;
    if (t * 32 >= d)
        return;
    ids += j * (e + 1);
    native += j * e;
    int count = ids[e];
    double total = 0.;
    for (int i = 0; i < count; i += 32) {
        int q = i + lane;
        int slot = q < count ? tile[t * e + ids[q]] : -1;
        float x = q < count ? native[q] : 0.f;
        unsigned live = __ballot_sync(0xffffffffu, slot >= 0);
        while (live) {
            int k = __ffs(live) - 1;
            int id = __shfl_sync(0xffffffffu, slot, k);
            float a = __shfl_sync(0xffffffffu, x, k);
            total = __fma_rn(double(a), double(coeff[32 * id + lane]), total);
            live &= live - 1u;
        }
    }
    if (t * 32 + lane < d)
        out[j * d + t * 32 + lane] = float(total);
}
