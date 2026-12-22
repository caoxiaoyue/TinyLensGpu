// exp(x) for x <= 0: select a power of two in steps of 1/32, then
// evaluate exp(r) for |r| <= log(2)/64. The omitted Taylor term is < 2.4e-15.
// Use expf in the far tails (x < -23), where absolute error is tiny.
// The grid, quadrature and PSF retain their full support.
__device__ double exp2frac[32] = {
    1.0000000000000000, 1.0218971486541166, 1.0442737824274138, 1.0671404006768237, 1.0905077326652577,
    1.1143867425958924, 1.1387886347566916, 1.1637248587775775, 1.1892071150027210, 1.2152473599804690,
    1.2418578120734840, 1.2690509571917332, 1.2968395546510096, 1.3252366431597413, 1.3542555469368927,
    1.3839098819638320, 1.4142135623730951, 1.4451808069770467, 1.4768261459394993, 1.5091644275934228,
    1.5422108254079407, 1.5759808451078865, 1.6104903319492543, 1.6457554781539649, 1.6817928305074290,
    1.7186192981224779, 1.7562521603732995, 1.7947090750031072, 1.8340080864093424, 1.8741676341103000,
    1.9152065613971474, 1.9571441241754002};
__device__ __forceinline__ double nonpos_exp(double x, double table) {
    // For a whole warp of small tails the FP32 exponential's absolute
    // error is below 5e-16 of the peak. This does not truncate a basis.
    // In mixed warps use a full mask for the table shuffle.
    if (!__any_sync(0xffffffffu, x > -23.))
        return double(expf(float(x)));
    bool tiny = x < -23.;
    int k = __float2int_rn(tiny ? 0.f : float(x) * 46.1662413f);
    double y = __shfl_sync(0xffffffffu, table, k & 31);
    int h = k >> 5;
    y = __hiloint2double(__double2hiint(y) + h * 1048576, __double2loint(y));
    double r = fma(double(k), -.02166084939249829092, x);
    double poly = fma(r, 1. / 120., 1. / 24.);
    poly = fma(r, poly, 1. / 6.);
    poly = fma(r, poly, .5);
    poly = fma(r, poly, 1.);
    double value = fma(y * r, poly, y);
    return tiny ? double(expf(float(x))) : value;
}
// Geometry rows are shared only for identical parameter objects. Widths
// remain independent and may be sampled, including within one group.
extern "C" __global__ void ellipticalRadius(const float *theta, const float *xy,
                                            double *radii, int rays, int groups, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, g = blockIdx.y, b = blockIdx.z;
    if (i >= rays) return;
    theta += (4 * groups + m) * b + 4 * g;
    double e = theta[0], f = theta[1], ex = e * e + f * f;
    double z = ex > .9999 * .9999 ? .9999 / sqrt(ex) : 1.;
    e *= z;
    f *= z;
    double x = double(xy[i]) - theta[2], y = double(xy[rays + i]) - theta[3];
    double inv = threadIdx.x % 32 == 0 ? 1. / (1. - e * e - f * f) : 0.;
    inv = __shfl_sync(__activemask(), inv, 0);
    double u = (1. - e) * x - f * y, v = (1. + e) * y - f * x;
    radii[(groups * b + g) * rays + i] = (u * u + v * v) * inv;
}

extern "C" __global__ void integrateLight(const double *radii, const float *theta,
        const int *group, double *binned, int m, int p, int groups, int samples) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y, b = blockIdx.z;
    double sigma = theta[b * (4 * groups + m) + 4 * groups + j];
    double f = sigma > 0. && isfinite(sigma) ? .5 / (sigma * sigma) : nan("");
    radii += (b * groups + group[j]) * samples * p;
    binned += (b * m + j) * p;
    if (samples == 16) {
        double x = i < 16 * p ? -radii[i] * f : 0.;
        double z = nonpos_exp(x, __ldg(exp2frac + threadIdx.x % 32));
#pragma unroll
        for (int k = 8; k; k /= 2) z += __shfl_down_sync(0xffffffffu, z, k, 16);
        if (i % 16 == 0 && i < 16 * p) binned[i/16] = z * f * .01989436788648691697111;
    } else if (i < p) {
        double total = 0.;
        for (int k = 0; k < samples; ++k) total += exp(-radii[i*samples+k] * f);
        binned[i] = total * f * .31830988618379067154 / samples;
    }
}

// Linear same convolution: retain negative coefficients and zero-extend edges.
extern "C" __global__ void blurLight(const double *src, const float *kernel,
        const int *active, float *out, int m, int p, int w, int n, int kh, int kw) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y, b = blockIdx.z;
    if (i >= n) return;
    int k = active[i];
    src += (b * m + j) * p;
    double value = 0.;
    for (int dy = 0; dy < kh; ++dy) {
        int y = k / w + (kh-1)/2 - dy;
        if (y < 0 || y >= p/w) continue;
        for (int dx = 0; dx < kw; ++dx) {
            int x = k % w + (kw-1)/2 - dx;
            if (x >= 0 && x < w) value = fma(src[y*w+x], double(kernel[dy*kw+dx]), value);
        }
    }
    int dst = (2 * b * m + j) * n + i;
    out[dst] = float(value);
    out[dst + m*n] = float(value - double(float(value)));
}

// For near-separable PSFs compute the leading outer product in FP64.
// Keep the full 21x21 residual, including the off-axis and tail coefficients.
// This residual is ~1e-8 of the PSF for the example. Otherwise use blurLight.
extern "C" __global__ void blurRows(const double *src, const float *psf, double *rows, float *small, int m,
                                    int p, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y, b = blockIdx.z;
    if (i >= p)
        return;
    int k = (b * m + j) * p + i;
    small[k] = float(src[k]);
    if (i % width < 10 || i % width >= width - 10)
        return;
    double a = 0., d = 0.;
#pragma unroll
    for (int x = 0; x < 20; x += 2) {
        a = fma(src[k + 10 - x], double(psf[210 + x]), a);
        d = fma(src[k + 9 - x], double(psf[211 + x]), d);
    }
    rows[k] = fma(src[k - 10], double(psf[230]), a + d);
}
extern "C" __global__ void blurResidual(const double *rows, const float *small, const float *ker,
                                        const int *ids, float *out, int m, int p, int w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y, b = blockIdx.z;
    if (i >= n)
        return;
    int k = ids[i];
    if (k < 10 * w || k >= p - 10 * w || k % w < 10 || k % w >= w - 10)
        return;
    int start = (b * m + j) * p + k + 10 * w;
    double exact = 0.;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
    for (int y = 0; y < 21; y++) {
        int line = start - y * w;
        exact = fma(rows[line], double(ker[y * 21 + 10]), exact);
#pragma unroll
        for (int x = 0; x < 21; x += 3) {
            s0 = fmaf(small[line + 10 - x], ker[441 + y * 21 + x], s0);
            s1 = fmaf(small[line + 9 - x], ker[442 + y * 21 + x], s1);
            s2 = fmaf(small[line + 8 - x], ker[443 + y * 21 + x], s2);
        }
    }
    double value = exact / double(ker[220]) + double((s0 + s1) + s2);
    int dst = (2 * b * m + j) * n + i;
    out[dst] = float(value);
    out[dst + m * n] = float(value - double(float(value)));
}
