// Small JAX FFI bridge, no synchronizations or host reads of solution data.
#include <cuda.h>

#include <cstdint>
#include <string>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using Buf = ffi::Buffer<ffi::F32>;
using Res = ffi::ResultBuffer<ffi::F32>;
static CUmodule mod = nullptr;
static CUfunction pivot, panel, update, residual, compensated, forward, evolve, gram64, gram128;
static CUcontext ctx = nullptr;
#define CHECK_INIT(call)                      \
    do {                                      \
        CUresult e = (call);                  \
        if (e != CUDA_SUCCESS) return int(e); \
    } while (0)
extern "C" int load_kernels(const char* path) {
    CHECK_INIT(cuInit(0));
    CUdevice gpu;
    CHECK_INIT(cuDeviceGet(&gpu, 0));
    CHECK_INIT(cuDevicePrimaryCtxRetain(&ctx, gpu));
    CHECK_INIT(cuCtxPushCurrent(ctx));
    auto load = [&]() -> int {
        CHECK_INIT(cuModuleLoad(&mod, path));
        CHECK_INIT(cuModuleGetFunction(&pivot, mod, "pivot32"));
        CHECK_INIT(cuModuleGetFunction(&panel, mod, "panel32"));
        CHECK_INIT(cuModuleGetFunction(&update, mod, "sweep32"));
        CHECK_INIT(cuModuleGetFunction(&residual, mod, "residual64"));
        CHECK_INIT(cuModuleGetFunction(&compensated, mod, "residual32"));
        CHECK_INIT(cuModuleGetFunction(&forward, mod, "forward32"));
        CHECK_INIT(cuModuleGetFunction(&evolve, mod, "evolve32"));
        CHECK_INIT(cuModuleGetFunction(&gram64, mod, "gram64"));
        CHECK_INIT(cuModuleGetFunction(&gram128, mod, "gram128"));
        return 0;
    };
    int status = load();
    CUcontext prev;
    CHECK_INIT(cuCtxPopCurrent(&prev));
    return status;
}
#define LAUNCH(f, nx, ny, nt, args)                                                      \
    do {                                                                                 \
        CUresult err = cuLaunchKernel(f, nx, ny, 1, nt, 1, 1, 0, stream, args, nullptr); \
        if (err != CUDA_SUCCESS) {                                                       \
            const char* s = "";                                                          \
            cuGetErrorString(err, &s);                                                   \
            return ffi::Error::Internal(std::string(#f) + ": " + s);                     \
        }                                                                                \
    } while (0)

static ffi::Error Sweep(CUstream stream, Buf a, Res out, Res panels, Res diag, int32_t pair) {
    CUcontext cur = nullptr;
    cuCtxGetCurrent(&cur);
    if (!ctx || cur != ctx)
        return ffi::Error::Internal("Expected the primary context of CUDA device 0");
    auto dim = a.dimensions();
    if (dim.size() < 2 || dim[dim.size() - 2] != dim.back() || dim.back() % 32 || dim.back() <= 0 ||
        dim.back() > 8192 || a.element_count() > 2147483647 || pair < 0 || pair > 2)
        return ffi::Error::InvalidArgument("Expected padded square matrix");
    int n = dim.back(), batch = a.element_count() / (n * n);
    if (batch > 65535 || (pair && (dim.size() < 3 || dim[dim.size() - 3] != 2)) ||
        out->element_count() != a.element_count() ||
        panels->element_count() != batch * (n + 32) * 32 || diag->element_count() != batch * n)
        return ffi::Error::InvalidArgument("Incorrect output size or batch size");
    if (!batch) return ffi::Error::Success();
    float *inp = a.typed_data(), *dst = out->typed_data(), *p = panels->typed_data(),
          *d = diag->typed_data();
    for (int k = 0; k < n; k += 32) {
        void* arg0[] = {&inp, &p, &d, &n, &k, &dst, &pair};
        LAUNCH(pivot, batch, 1, 32, arg0);
        void* arg1[] = {&inp, &p, &n, &k, &dst, &pair};
        LAUNCH(panel, n / 32, batch, 128, arg1);
        void* arg2[] = {&inp, &dst, &p, &n, &k, &pair};
        LAUNCH(update, (n / 32) * (n / 32 + 1) / 2, batch, 64, arg2);
        inp = dst;
    }
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(Sweep32, Sweep,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Arg<Buf>()
                                  .Ret<Buf>()
                                  .Ret<Buf>()
                                  .Ret<Buf>()
                                  .Attr<int32_t>("pair"),
                              {ffi::Traits::kCmdBufferCompatible});

static ffi::Error Residual(CUstream stream, Buf a, Buf x, Buf b, Res r, int32_t fp32) {
    auto dims = x.dimensions();
    if (!dims.size() || dims.back() < 1 || dims.back() > 8192 || a.element_count() > 2147483647)
        return ffi::Error::InvalidArgument("Invalid RHS or index overflow");
    int n = dims.back(), batch = x.element_count() / n;
    if (a.element_count() != x.element_count() * n || b.element_count() != x.element_count() ||
        r->element_count() != x.element_count() || batch > 65535)
        return ffi::Error::InvalidArgument("Residual dimensions disagree");
    if (!batch) return ffi::Error::Success();
    float *pa = a.typed_data(), *px = x.typed_data(), *pb = b.typed_data(), *pr = r->typed_data();
    void* args[] = {&pa, &px, &pb, &pr, &n};
    CUfunction kernel = fp32 ? compensated : residual;
    LAUNCH(kernel, n, batch, 128, args);
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(ResidualAccurate, Residual,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Arg<Buf>()
                                  .Arg<Buf>()
                                  .Arg<Buf>()
                                  .Ret<Buf>()
                                  .Attr<int32_t>("fp32"),
                              {ffi::Traits::kCmdBufferCompatible});

static ffi::Error Forward(CUstream stream, Buf l, Buf r, Res y) {
    auto dims = r.dimensions();
    if (!dims.size() || dims.back() < 1 || dims.back() > 8192)
        return ffi::Error::InvalidArgument("RHS size outside [1,8192]");
    int n = dims.back(), batch = r.element_count() / n;
    if (l.element_count() != r.element_count() * n || y->element_count() != r.element_count() ||
        l.element_count() > 2147483647 || batch > 65535)
        return ffi::Error::InvalidArgument("Triangular solve dimensions disagree");
    if (!batch) return ffi::Error::Success();
    float *pl = l.typed_data(), *pr = r.typed_data(), *py = y->typed_data();
    void* args[] = {&pl, &pr, &py, &n};
    CUresult err =
        cuLaunchKernel(forward, batch, 1, 1, 512, 1, 1, n * sizeof(float), stream, args, nullptr);
    if (err != CUDA_SUCCESS) return ffi::Error::Internal("forward32 kernel launch failed");
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    Forward32, Forward,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>().Arg<Buf>().Arg<Buf>().Ret<Buf>(),
    {ffi::Traits::kCmdBufferCompatible});

static ffi::Error Evolve(CUstream stream, Buf a, Buf b, Buf v, Res result, int32_t steps,
                         int32_t mode, float alpha) {
    auto dims = b.dimensions();
    if (dims.size() == 0 || dims.back() < 1 || dims.back() > 8192 || steps < 2 || steps > 512 ||
        (mode != 0 && mode != 1))
        return ffi::Error::InvalidArgument("Invalid evolution dimensions or options");
    int n = dims.back();
    if (a.element_count() != b.element_count() * n || v.element_count() != b.element_count() ||
        result->element_count() != 4 * b.element_count() || a.element_count() > 2147483647 ||
        b.element_count() / n > 65535)
        return ffi::Error::InvalidArgument("Evolution dimension or index overflow");
    int batch = b.element_count() / n;
    if (!batch) return ffi::Error::Success();
    float *pa = a.typed_data(), *pb = b.typed_data(), *pv = v.typed_data(),
          *out = result->typed_data();
    for (int k = 0; k < steps; k++) {
        float relax = mode ? float(k) / (k + 3.f) : alpha;
        void* args[] = {&pa, &pb, &pv, &out, &n, &k, &mode, &relax};
        LAUNCH(evolve, (n + 3) / 4, batch, 128, args);
    }
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(Evolve32, Evolve,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Arg<Buf>()
                                  .Arg<Buf>()
                                  .Arg<Buf>()
                                  .Ret<Buf>()
                                  .Attr<int32_t>("steps")
                                  .Attr<int32_t>("mode")
                                  .Attr<float>("alpha"),
                              {ffi::Traits::kCmdBufferCompatible});

static ffi::Error Gram(CUstream stream, Buf a, Res out, int32_t triangular) {
    auto dim = a.dimensions();
    if (dim.size() < 2 || dim.back() < 1 || dim[dim.size() - 2] < 1 ||
        dim[dim.size() - 2] > 8192 || dim[dim.size() - 2] % 4 || dim.back() % 8 ||
        a.element_count() > 2147483647 || out->element_count() > 2147483647)
        return ffi::Error::InvalidArgument("Invalid padded Gram matrix dimensions");
    if (!a.element_count()) return ffi::Error::Success();
    int n = dim[dim.size() - 2], k = dim.back();
    int batch = a.element_count() / (size_t(n) * k);
    if (batch > 65535 || out->element_count() != size_t(batch) * n * n)
        return ffi::Error::InvalidArgument("Invalid Gram matrix batch or output");
    float *pa = a.typed_data(), *pc = out->typed_data();
    int tile = triangular || n < 1800 ? 64 : 128;
    int count = (n + tile - 1) / tile;
    void* args[] = {&pa, &pc, &n, &k, &triangular};
    CUfunction kernel = tile == 64 ? gram64 : gram128;
    LAUNCH(kernel, count * (count + 1) / 2, batch, tile * tile / 64, args);
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(Gram32, Gram,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Arg<Buf>()
                                  .Ret<Buf>()
                                  .Attr<int32_t>("triangular"),
                              {ffi::Traits::kCmdBufferCompatible});
