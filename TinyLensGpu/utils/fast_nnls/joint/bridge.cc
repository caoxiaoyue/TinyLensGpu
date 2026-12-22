#include <cuda.h>
#include <algorithm>
#include <cstdint>
#include <string>
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;
using F = ffi::Buffer<ffi::F32>;
using I = ffi::Buffer<ffi::S32>;
using Fo = ffi::ResultBuffer<ffi::F32>;
using Io = ffi::ResultBuffer<ffi::S32>;
static CUmodule mod;
static CUcontext ctx;
static CUfunction metricK, totalK, revealK, signReveal, smallK, testK;
static int enough_memory = 0;
extern "C" int can_predict() { return enough_memory; }
static CUfunction fusedK, rapidK, signedK, signedUp;
static CUfunction lateK, lateReveal, pairedK;
static CUfunction idsK, packK;
static CUfunction pivotK, panelK, panelUp, groupUp64;
static CUfunction rot0, rot1, active4K, active9K;
static CUfunction normK, gramK, cholK, whiteK;
#define INIT(cmd)                                                                                          \
    do {                                                                                                   \
        CUresult e = (cmd);                                                                                \
        if (e != CUDA_SUCCESS)                                                                             \
            return int(e);                                                                                 \
    } while (0)
extern "C" int init(const char *path) {
    INIT(cuInit(0));
    CUdevice dev;
    INIT(cuDeviceGet(&dev, 0));
    INIT(cuDevicePrimaryCtxRetain(&ctx, dev));
    INIT(cuCtxPushCurrent(ctx));
    int rc = [&]() -> int {
        INIT(cuModuleLoad(&mod, path));
        INIT(cuModuleGetFunction(&normK, mod, "noise64"));
        INIT(cuModuleGetFunction(&gramK, mod, "gramL"));
        INIT(cuModuleGetFunction(&cholK, mod, "cholL"));
        INIT(cuModuleGetFunction(&whiteK, mod, "whitenL"));
        INIT(cuModuleGetFunction(&rot0, mod, "rotate0"));
        INIT(cuModuleGetFunction(&rot1, mod, "rotate1"));
        INIT(cuModuleGetFunction(&active4K, mod, "active4"));
        INIT(cuModuleGetFunction(&active9K, mod, "active9"));
        INIT(cuModuleGetFunction(&pivotK, mod, "pivot32"));
        INIT(cuModuleGetFunction(&panelK, mod, "panel32"));
        INIT(cuModuleGetFunction(&panelUp, mod, "grouped32"));
        INIT(cuModuleGetFunction(&groupUp64, mod, "bulk64"));
        INIT(cuModuleGetFunction(&idsK, mod, "compactIds"));
        INIT(cuModuleGetFunction(&packK, mod, "gatherG"));
        INIT(cuModuleGetFunction(&fusedK, mod, "sweepPanel32"));
        INIT(cuModuleGetFunction(&rapidK, mod, "fastPanel32"));
        INIT(cuModuleGetFunction(&signedK, mod, "signedPanel32"));
        INIT(cuModuleGetFunction(&signedUp, mod, "signed32"));
        INIT(cuModuleGetFunction(&revealK, mod, "revealPos"));
        INIT(cuModuleGetFunction(&signReveal, mod, "revealSigned"));
        INIT(cuModuleGetFunction(&lateK, mod, "latePanel32"));
        INIT(cuModuleGetFunction(&pairedK, mod, "doublePanel"));
        INIT(cuModuleGetFunction(&lateReveal, mod, "revealLate"));
        INIT(cuModuleGetFunction(&smallK, mod, "compactSolveFaces"));
        INIT(cuModuleGetFunction(&testK, mod, "compactAssess"));
        int optin = 0;
        INIT(cuDeviceGetAttribute(&optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev));
        if (optin >= 128 * 128 * 4 + 2048)
            enough_memory = cuFuncSetAttribute(smallK, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                               128 * 128 * 4) == CUDA_SUCCESS;
        INIT(cuModuleGetFunction(&metricK, mod, "scoreTerms"));
        INIT(cuModuleGetFunction(&totalK, mod, "scoreTotal"));
        return 0;
    }();
    CUcontext prev;
    INIT(cuCtxPopCurrent(&prev));
    return rc;
}
#define CHECK(expr)                                                                                        \
    if (!(expr))                                                                                           \
    return ffi::Error::InvalidArgument(#expr)
#define LAUNCH(name, gx, gy, block, smem, args)                                                            \
    do {                                                                                                   \
        CUresult e = cuLaunchKernel(name, gx, gy, 1, block, 1, 1, smem, stream, args, nullptr);            \
        if (e != CUDA_SUCCESS) {                                                                           \
            const char *msg = "";                                                                          \
            cuGetErrorString(e, &msg);                                                                     \
            return ffi::Error::Internal(std::string(#name) + msg);                                         \
        }                                                                                                  \
    } while (0)
#define BIND ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>()
#define CB {ffi::Traits::kCmdBufferCompatible}
static ffi::Error basis(CUstream stream, F L, F noise, F low, Fo Q, Fo R, Fo work, float eps) {
    CHECK(L.dimensions().size() >= 2);
    int n = L.dimensions()[L.dimensions().size() - 2], p = L.dimensions().back();
    CHECK(n >= 1 && n <= 64 && p > 0 && p <= 1000000 && L.element_count() <= 2147483647);
    int batch = L.element_count() / (n * p);
    CHECK(batch <= 65535 && noise.element_count() == batch * p && Q->element_count() == L.element_count() &&
          R->element_count() == 4 * batch * n * n &&
          work->element_count() == size_t(batch) * 2 * n * (p + 2 * n) && eps > 0);
    if (!batch)
        return ffi::Error::Success();
    auto l = L.typed_data(), s = noise.typed_data(), q = Q->typed_data(), r = R->typed_data();
    auto y = reinterpret_cast<double *>(work->typed_data());
    auto h = y + batch * n * p, t = h + batch * n * n;
    CHECK(low.element_count() == L.element_count() || low.element_count() == size_t(batch));
    float *lo = low.element_count() == L.element_count() ? low.typed_data() : nullptr;
    void *arg0[] = {&l, &s, &y, &n, &p, &lo};
    void *arg1[] = {&y, &h, &n, &p, &eps};
    void *arg2[] = {&h, &t, &r, &n};
    void *arg3[] = {&y, &t, &q, &n, &p};
    LAUNCH(normK, (n * p + 255) / 256, batch, 256, 0, arg0);
    LAUNCH(gramK, n * (n + 1) / 2, batch, 256, 0, arg1);
    LAUNCH(cholK, batch, 1, 256, n * n * 8, arg2);
    LAUNCH(whiteK, ((p + 127) / 128) * n, batch, 128, 0, arg3);
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(Basis, basis,
                              BIND.Arg<F>().Arg<F>().Arg<F>().Ret<F>().Ret<F>().Ret<F>().Attr<float>("eps"),
                              CB);

static ffi::Error rotated(CUstream stream, F R, F M, F b, F warm, Fo x, Fo z, Io steps, Fo tmp) {
    CHECK(b.dimensions().size() > 0);
    int n = b.dimensions().back();
    CHECK(n > 0 && n <= 64 && b.element_count() <= 2147483647 / (2 * n));
    int batch = b.element_count() / n, N = n * n;
    CHECK(batch <= 65535 && M.element_count() == size_t(batch) * N &&
          R.element_count() == 4 * M.element_count() && warm.element_count() == b.element_count() &&
          x->element_count() == b.element_count() && z->element_count() == 2 * b.element_count() &&
          steps->element_count() == batch && tmp->element_count() == size_t(2 * batch) * (2 * N + n));
    if (!batch)
        return ffi::Error::Success();
    auto r = R.typed_data(), a = M.typed_data(), q = b.typed_data(), w = warm.typed_data(),
         y = x->typed_data(), s = z->typed_data();
    auto t = reinterpret_cast<double *>(tmp->typed_data()), h = t + batch * N, u = h + batch * N;
    auto it = steps->typed_data();
    void *arg0[] = {&r, &a, &t, &n};
    void *arg1[] = {&r, &t, &q, &h, &u, &n};
    void *arg2[] = {&h, &u, &r, &w, &y, &s, &it, &n};
    LAUNCH(rot0, (N + 7) / 8, batch, 128, 0, arg0);
    LAUNCH(rot1, (n * (n + 1) / 2 + n + 7) / 8, batch, 128, 0, arg1);
    CUfunction f = n <= 44 ? active4K : active9K;
    LAUNCH(f, batch, 1, 256, N * 8, arg2);
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(Rotated, rotated,
                              BIND.Arg<F>().Arg<F>().Arg<F>().Arg<F>().Ret<F>().Ret<F>().Ret<I>().Ret<F>(),
                              CB);

static ffi::Error single(CUstream stream, F H, Fo out, Fo diag, Fo work, int32_t depth) {
    CHECK(H.dimensions().size() >= 2);
    int n = H.dimensions().back();
    int opt = depth / 64;
    depth %= 64;
    CHECK(opt >= 0 && opt <= 5 && n > 0 && n <= 8192 && depth > 0 && depth <= 12 && n % 32 == 0 &&
          H.element_count() <= 2147483647);
    int batch = H.element_count() / (n * n);
    CHECK(batch <= 65535 && H.element_count() == size_t(batch) * n * n &&
          out->element_count() == H.element_count() && diag->element_count() == batch * n &&
          work->element_count() == size_t(batch) * depth * (n + 32) * 32 &&
          work->element_count() <= 2147483647);
    if (!batch)
        return ffi::Error::Success();
    auto inp = H.typed_data(), dst = out->typed_data(), d = diag->typed_data(), p = work->typed_data();
    int tiles = n / 32, pair = 0;
    CUfunction update = opt == 3 ? signedUp : panelUp;
    for (int first = 0; first < n; first += depth * 32) {
        int count = std::min(int(depth), (n - first) / 32);
        int reveal = 1;
        const bool fusedPair = opt == 5 && depth == 2 && count == 2;
        if (fusedPair) {
            void *args[] = {&inp, &p, &d, &n, &first};
            LAUNCH(pairedK, tiles, batch, 128, 0, args);
        }
        for (int q = 0; !fusedPair && q < count; q++) {
            int k = first + q * 32;
            if (q && depth == 2 && opt >= 2) {
                float *pc = p + q * batch * (n + 32) * 32;
                void *args[] = {&inp, &p, &pc, &d, &n, &k};
                CUfunction fx = opt >= 4 ? lateReveal : (opt == 2 ? revealK : signReveal);
                LAUNCH(fx, tiles, batch, 128, 0, args);
                continue;
            }
            if (q) {
                void *args[] = {&inp, &dst, &p, &n, &first, &q, &reveal};
                LAUNCH(update, tiles, batch, 64, 0, args);
            }
            float *current = q ? dst : inp;
            float *pc = p + q * batch * (n + 32) * 32;
            void *arg0[] = {&current, &pc, &d, &n, &k, &dst, &pair};
            void *arg1[] = {&current, &pc, &n, &k, &dst, &pair};
            if (opt) {
                CUfunction f = opt >= 4 ? lateK : (opt == 1 ? fusedK : (opt == 3 ? signedK : rapidK));
                LAUNCH(f, tiles, batch, 128, 0, arg0);
            } else {
                LAUNCH(pivotK, batch, 1, 32, 0, arg0);
                LAUNCH(panelK, tiles, batch, 128, 0, arg1);
            }
        }
        reveal = 0;
        if (n >= 1280 && depth % 2 == 0 && opt != 3) {
            int tiles64 = (tiles + 1) / 2;
            void *args[] = {&inp, &dst, &p, &n, &first, &count};
            LAUNCH(groupUp64, tiles64 * (tiles64 + 1) / 2, batch, 64, 0, args);
        } else {
            void *args[] = {&inp, &dst, &p, &n, &first, &count, &reveal};
            LAUNCH(update, tiles * (tiles + 1) / 2, batch, 64, 0, args);
        }
        inp = dst;
    }
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(Single, single,
                              BIND.Arg<F>().Ret<F>().Ret<F>().Ret<F>().Attr<int32_t>("depth"), CB);

static ffi::Error pack(CUstream stream, F G, I mask, F V, F p, Fo A, Fo Z, Io ids, int32_t size) {
    CHECK(p.dimensions().size() >= 1 && V.dimensions().size() >= 2 && Z->dimensions().size() >= 2);
    int n = p.dimensions().back(), m = V.dimensions().back(), pitch = Z->dimensions().back();
    CHECK(n > 0 && n <= 8192 && size > 0 && size <= 8192 && m > 0 && m <= 64 && pitch > m &&
          pitch <= m + 32);
    CHECK(p.element_count() <= 2147483647 / n && G.element_count() == p.element_count() * n);
    int batch = p.element_count() / n;
    CHECK(batch <= 65535 && A->element_count() <= 2147483647 && Z->element_count() <= 2147483647);
    CHECK(mask.element_count() == p.element_count() && V.element_count() == p.element_count() * m &&
          ids->element_count() == size_t(batch) * size &&
          A->element_count() == ids->element_count() * size &&
          Z->element_count() == ids->element_count() * pitch && V.element_count() <= 2147483647);
    if (!batch)
        return ffi::Error::Success();
    auto i = ids->typed_data(), m0 = mask.typed_data();
    auto g = G.typed_data(), v = V.typed_data(), p0 = p.typed_data(), a = A->typed_data(),
         z = Z->typed_data();
    void *arg0[] = {&m0, &i, &n, &size};
    void *arg1[] = {&g, &v, &p0, &i, &a, &z, &n, &m, &size, &pitch};
    LAUNCH(idsK, batch, 1, 256, 0, arg0);
    LAUNCH(packK, (size * (size + pitch) + 255) / 256, batch, 256, 0, arg1);
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    Packed, pack, BIND.Arg<F>().Arg<I>().Arg<F>().Arg<F>().Ret<F>().Ret<F>().Ret<I>().Attr<int32_t>("size"),
    CB);

static ffi::Error score(CUstream stream, F design, F reg, F data, F noise, F x, F params, F low, F light, Fo out,
                        Fo work) {
    CHECK(data.dimensions().size() >= 1 && x.dimensions().size() >= 1 && reg.dimensions().size() >= 2);
    int p = data.dimensions().back(), q = x.dimensions().back(), n = reg.dimensions().back();
    CHECK(p > 0 && p <= 1000000 && n > 0 && n <= 8192 && q > n && q <= n + 64);
    int m = q - n;
    CHECK(data.element_count() <= 2147483647 && reg.element_count() <= 2147483647 &&
          design.element_count() <= 2147483647 && noise.element_count() == data.element_count());
    int batch = data.element_count() / p;
    CHECK(batch <= 65535 && design.element_count() == data.element_count() * n &&
          light.element_count() == data.element_count() * m &&
          reg.element_count() == size_t(batch) * n * n && x.element_count() == size_t(batch) * q &&
          params.element_count() == size_t(batch) * 7 && out->element_count() == size_t(batch) * 5 &&
          work->element_count() == size_t(batch) * (p + q) * 2);
    if (!batch)
        return ffi::Error::Success();
    auto a = design.typed_data(), r = reg.typed_data(), y = data.typed_data(), sigma = noise.typed_data();
    auto sol = x.typed_data(), v = params.typed_data(), dst = out->typed_data();
    auto z = reinterpret_cast<double *>(work->typed_data());
    CHECK(low.element_count() == size_t(batch) * p * m || low.element_count() == size_t(batch));
    float *lo = low.element_count() == size_t(batch) * p * m ? low.typed_data() : nullptr;
    auto hi = light.typed_data();
    void *arg0[] = {&a, &r, &y, &sigma, &sol, &z, &n, &m, &p, &lo, &hi};
    void *arg1[] = {&z, &v, &dst, &n, &m, &p};
    LAUNCH(metricK, (p + q + 3) / 4, batch, 128, 0, arg0);
    LAUNCH(totalK, batch, 1, 256, 0, arg1);
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    Score, score, BIND.Arg<F>().Arg<F>().Arg<F>().Arg<F>().Arg<F>().Arg<F>().Arg<F>().Arg<F>().Ret<F>().Ret<F>(),
    CB);

static ffi::Error predictSet(CUstream stream, F H, F c, F scales, Io jobs, Io meta, Fo y, Fo u,
                             int rounds) {
    CHECK(enough_memory && c.dimensions().size() > 0);
    int n = c.dimensions().back();
    CHECK(n > 0 && n <= 8192 && c.element_count() <= 2147483647 / n);
    int batch = c.element_count() / n;
    CHECK(rounds > 0 && rounds <= 32 && batch <= 65535 && H.element_count() == size_t(batch) * n * n &&
          c.element_count() == scales.element_count() && jobs->element_count() == c.element_count() &&
          y->element_count() == c.element_count() && u->element_count() == c.element_count() &&
          meta->element_count() == size_t(batch) * 130);
    if (!batch)
        return ffi::Error::Success();
    auto a = H.typed_data(), r = c.typed_data(), d = scales.typed_data(), s = y->typed_data(),
         l = u->typed_data();
    auto j = jobs->typed_data(), m = meta->typed_data();
    for (int step = 0; step < rounds; ++step) {
        void *args0[] = {&a, &r, &d, &n, &step, &j, &m, &s, &l};
        void *args1[] = {&a, &r, &d, &n, &l, &m, &s, &j};
        LAUNCH(smallK, batch, 1, 384, 128 * 128 * 4, args0);
        LAUNCH(testK, (n + 31) / 32, batch, 256, 0, args1);
    }
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PredictSet, predictSet,
    BIND.Arg<F>().Arg<F>().Arg<F>().Ret<I>().Ret<I>().Ret<F>().Ret<F>().Attr<int32_t>("rounds"), CB);

