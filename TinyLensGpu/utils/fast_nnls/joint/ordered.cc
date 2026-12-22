// Typed FFI for the optional deterministic projection.
#include <cuda.h>
#include <cstdint>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using F = ffi::Buffer<ffi::F32>;
using I = ffi::Buffer<ffi::S32>;
using Fo = ffi::ResultBuffer<ffi::F32>;
using Io = ffi::ResultBuffer<ffi::S32>;
static CUmodule module;
static CUcontext context;
static CUfunction binner, packer, project;

#define INIT(cmd) do { auto status = (cmd); if (status != CUDA_SUCCESS) return int(status); } while(0)
extern "C" int init(const char *path) {
    INIT(cuInit(0));
    CUdevice device;
    INIT(cuDeviceGet(&device, 0));
    INIT(cuDevicePrimaryCtxRetain(&context, device));
    INIT(cuCtxPushCurrent(context));
    int status = [&]() -> int {
        INIT(cuModuleLoad(&module, path));
        INIT(cuModuleGetFunction(&binner, module, "OrderedBin"));
        INIT(cuModuleGetFunction(&packer, module, "OrderedPack"));
        INIT(cuModuleGetFunction(&project, module, "OrderedPSF"));
        return 0;
    }();
    CUcontext prev;
    INIT(cuCtxPopCurrent(&prev));
    return status;
}

#define REQUIRE(cond) if (!(cond)) return ffi::Error::InvalidArgument(#cond)
#define LAUNCH(cmd) do { CUresult status = (cmd); if (status != CUDA_SUCCESS) { \
    const char *message = "CUDA launch failed"; cuGetErrorString(status, &message); \
    return ffi::Error::Internal(message); } } while(0)

static ffi::Error execute(CUstream stream, F w, I idx, I groups, I tile, F coeff, Fo out, Fo v, Io ids) {
    REQUIRE(v->dimensions().size() >= 2 && out->dimensions().size() >= 2);
    int e = v->dimensions().back(), d = out->dimensions().back();
    int n = v->dimensions()[v->dimensions().size()-2];
    REQUIRE(e > 0 && e <= 4096 && d > 0 && d <= 32768 && n > 0 && n <= 8192);
    REQUIRE(w.element_count() <= INT32_MAX && w.element_count() == idx.element_count());
    int batch = w.element_count() / (64 * e);
    REQUIRE(batch > 0 && 64LL * e * batch == w.element_count() && batch * n <= 65535);
    REQUIRE(groups.element_count() == 16 * e && tile.element_count() == ((d + 31) / 32) * e);
    REQUIRE(coeff.element_count() > 0 && coeff.element_count() % 32 == 0);
    REQUIRE(v->element_count() == batch * n * e && ids->element_count() == batch * n * (e + 1));
    REQUIRE(out->element_count() == int64_t(batch) * n * d);
    auto a = w.typed_data(), b = coeff.typed_data(), z = v->typed_data(), y = out->typed_data();
    auto i = idx.typed_data(), g = groups.typed_data(), h = tile.typed_data(), q = ids->typed_data();
    // The immutable mapping and tile indices are constructed and checked in Python.
    void *bin_args[] = {&a, &i, &g, &z, &e, &n};
    void *pack_args[] = {&z, &q, &e};
    void *proj_args[] = {&z, &q, &h, &b, &y, &e, &d};
    LAUNCH(cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(z), 0, v->element_count(), stream));
    LAUNCH(cuLaunchKernel(binner, (e + 3) / 4, batch, 1, 256, 1, 1, 0, stream, bin_args, nullptr));
    LAUNCH(cuLaunchKernel(packer, n * batch, 1, 1, 256, 1, 1, 0, stream, pack_args, nullptr));
    LAUNCH(cuLaunchKernel(project, (d + 255) / 256, n * batch, 1, 256, 1, 1, 0, stream, proj_args, nullptr));
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(Ordered, execute,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>().Arg<F>().Arg<I>().Arg<I>()
        .Arg<I>().Arg<F>().Ret<F>().Ret<F>().Ret<I>(),
    {ffi::Traits::kCmdBufferCompatible});
