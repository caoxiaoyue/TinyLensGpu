// Separate, optional FFI module for large source grids on SM 80+.
// Compile as one translation unit. The standard entry points and their
// CUDA module/context loader remain private to this shared library.
#include <algorithm>
#include "gpu_ffi.cc"

static CUfunction grouped, bulk, pack, half_evolve;
extern "C" int load_large(const char* path) {
    int ret = load_kernels(path);
    if (ret) return ret;
    CHECK_INIT(cuCtxPushCurrent(ctx));
    auto load = [&]() -> int {
        CHECK_INIT(cuModuleGetFunction(&grouped, mod, "grouped32"));
        CHECK_INIT(cuModuleGetFunction(&bulk, mod, "bulk64"));
        CHECK_INIT(cuModuleGetFunction(&pack, mod, "pack32"));
        CHECK_INIT(cuModuleGetFunction(&half_evolve, mod, "evolve16"));
        return 0;
    };
    ret = load();
    CUcontext prev;
    CHECK_INIT(cuCtxPopCurrent(&prev));
    return ret;
}

static ffi::Error BlockFactor(CUstream stream, Buf a, Res out, Res panels, Res diag, int32_t fp32) {
    CUcontext cur = nullptr;
    cuCtxGetCurrent(&cur);
    if (!ctx || cur != ctx)
        return ffi::Error::Internal("Expected primary context of CUDA device 0");
    auto dim = a.dimensions();
    if (dim.size() < 3 || dim[dim.size() - 3] != 2 || dim[dim.size() - 2] != dim.back() ||
        dim.back() % 32 || dim.back() <= 0 || dim.back() > 8192 || a.element_count() > 2147483647 ||
        panels->element_count() > 2147483647)
        return ffi::Error::InvalidArgument("Expected padded pairs of square matrices");
    constexpr int depth = 4;
    int pair = 2;
    int n = dim.back(), batch = a.element_count() / (n * n);
    if (batch > 65535 || out->element_count() != a.element_count() ||
        panels->element_count() != size_t(fp32 ? depth : 2 * depth) * batch * (n + 32) * 32 ||
        diag->element_count() != size_t(batch) * n)
        return ffi::Error::InvalidArgument("Incorrect workspace or batch size");
    if (!batch) return ffi::Error::Success();
    float* inp = a.typed_data();
    float* dst = out->typed_data();
    float* p = panels->typed_data();
    float* d = diag->typed_data();
    int tiles = n / 32;
    for (int first = 0; first < n; first += 32 * depth) {
        int count = std::min(depth, (n - first) / 32);
        int reveal = 1;
        for (int q = 0; q < count; ++q) {
            int k = first + 32 * q;
            if (q) {
                void* args[] = {&inp, &dst, &p, &n, &first, &q, &reveal};
                LAUNCH(grouped, tiles, batch, 64, args);
            }
            float* current = q ? dst : inp;
            float* pc = p + q * batch * (n + 32) * 32;
            void* a0[] = {&current, &pc, &d, &n, &k, &dst, &pair};
            LAUNCH(pivot, batch, 1, 32, a0);
            void* a1[] = {&current, &pc, &n, &k, &dst, &pair};
            LAUNCH(panel, tiles, batch, 128, a1);
        }
        if (fp32) {
            int size = (tiles + 1) / 2;
            void* args[] = {&inp, &dst, &p, &n, &first, &count};
            LAUNCH(bulk, size * (size + 1) / 2, batch, 64, args);
        } else {
            reveal = 0;
            void* a3[] = {&p, &n};
            LAUNCH(pack, tiles * count, batch, 256, a3);
            void* a2[] = {&inp, &dst, &p, &n, &first, &count, &reveal};
            LAUNCH(grouped, tiles * (tiles + 1) / 2, batch, 64, a2);
        }
        inp = dst;
    }
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(BlockFactor32, BlockFactor,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Arg<Buf>()
                                  .Ret<Buf>()
                                  .Ret<Buf>()
                                  .Ret<Buf>()
                                  .Attr<int32_t>("fp32"),
                              {ffi::Traits::kCmdBufferCompatible});

using HalfMatrix = ffi::Buffer<ffi::F16>;
static ffi::Error HalfStep(CUstream stream, HalfMatrix a, Buf b, Buf v, Res result, int32_t steps,
                           float alpha) {
    auto dims = b.dimensions();
    if (!dims.size() || dims.back() < 4 || dims.back() > 8192 || dims.back() % 4 || steps < 2 ||
        steps > 512 || a.element_count() > 2147483647)
        return ffi::Error::InvalidArgument("Invalid half step parameters");
    int n = dims.back();
    if (a.element_count() != b.element_count() * n || v.element_count() != b.element_count() ||
        result->element_count() != 4 * b.element_count() || b.element_count() / n > 65535)
        return ffi::Error::InvalidArgument("Invalid half step buffers");
    int batch = b.element_count() / n;
    if (!batch) return ffi::Error::Success();
    auto* pa = a.typed_data();
    float *pb = b.typed_data(), *pv = v.typed_data(), *out = result->typed_data();
    for (int k = 0; k < steps; ++k) {
        void* args[] = {&pa, &pb, &pv, &out, &n, &k, &alpha};
        LAUNCH(half_evolve, (n + 3) / 4, batch, 128, args);
    }
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(HalfStep32, HalfStep,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<CUstream>>()
                                  .Arg<HalfMatrix>()
                                  .Arg<Buf>()
                                  .Arg<Buf>()
                                  .Ret<Buf>()
                                  .Attr<int32_t>("steps")
                                  .Attr<float>("alpha"),
                              {ffi::Traits::kCmdBufferCompatible});
