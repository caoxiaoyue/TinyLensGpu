// JAX FFI bridge for the small parametric design solver (one visible GPU).
#include <cuda.h>
#include <climits>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using F = ffi::Buffer<ffi::F32>;
using Out = ffi::ResultBuffer<ffi::F32>;
static CUfunction gram32, gram64, pivot, pivot40, pivot60, pivot80, pivot120;

extern "C" int init(const char *path) {
    CUdevice device;
    CUcontext context;
    CUmodule module;
    CUresult rc = cuInit(0);
    if (rc == CUDA_SUCCESS) rc = cuDeviceGet(&device, 0);
    if (rc == CUDA_SUCCESS) rc = cuDevicePrimaryCtxRetain(&context, device);
    if (rc != CUDA_SUCCESS) return rc;
    rc = cuCtxPushCurrent(context);
    if (rc == CUDA_SUCCESS) {
        rc = cuModuleLoad(&module, path);
        auto get = [&](CUfunction *fn, const char *name) {
            if (rc == CUDA_SUCCESS) rc = cuModuleGetFunction(fn, module, name);
        };
        get(&gram32, "gram32");
        get(&gram64, "gram64");
        get(&pivot, "pivot0");
        get(&pivot40, "pivot40");
        get(&pivot60, "pivot60");
        get(&pivot80, "pivot80");
        get(&pivot120, "pivot120");
        CUcontext previous;
        CUresult pop = cuCtxPopCurrent(&previous);
        if (rc == CUDA_SUCCESS) rc = pop;
    }
    if (rc != CUDA_SUCCESS) cuDevicePrimaryCtxRelease(device);
    return rc;
}

static ffi::Error run(CUstream stream, F design, F rhs, Out x, Out inv, Out scratch,
                      float stabilizer) {
    auto shape = design.dimensions();
    if (shape.size() < 2 || design.element_count() > INT_MAX)
        return ffi::Error::InvalidArgument("invalid MGE design size");
    int n = shape[shape.size()-1], m = shape[shape.size()-2];
    if (n < 1 || n > 128 || m < 1 || m > 128*65535)
        return ffi::Error::InvalidArgument("unsupported MGE design shape");
    int batch = design.element_count() / (m*n);
    if (!batch) return ffi::Error::Success();
    int chunks = (m+127)/128;
    size_t stride = n*(n+1);
    // One FP64 tableau for large systems and one FP32 Gram per row strip.
    size_t work = n > 64 ? 2*stride*batch : 0;
    if (batch > 65535 || rhs.element_count() != size_t(batch)*m ||
        x->element_count() != size_t(batch)*n || inv->element_count() != size_t(batch)*n*n ||
        scratch->element_count() != work + stride*batch*chunks ||
        scratch->element_count() > INT_MAX)
        return ffi::Error::InvalidArgument("invalid MGE batch buffers");
    auto A = design.typed_data(), b = rhs.typed_data();
    auto tmp = scratch->typed_data(), gram = tmp + work;
    auto coef = x->typed_data(), inverse = inv->typed_data();
    bool large_tile = n > 32 && n < 64;
    int tiles = large_tile ? 1 : (n+32)/32;
    void *args[] = {&A, &b, &gram, &m, &n};
    CUresult rc = cuLaunchKernel(large_tile ? gram64 : gram32, tiles*tiles, chunks,
                                 batch, 64, 1, 1, 0, stream, args, nullptr);
    if (rc != CUDA_SUCCESS) return ffi::Error::Internal("MGE Gram launch failed");
    CUfunction fn = pivot;
    switch (n) {
        case 40: fn = pivot40; break;
        case 60: fn = pivot60; break;
        case 80: fn = pivot80; break;
        case 120: fn = pivot120; break;
    }
    double ridge = stabilizer;
    void *pivots[] = {&gram, &chunks, &coef, &inverse, &tmp, &n, &ridge};
    rc = cuLaunchKernel(fn, batch, 1, 1, 128, 1, 1, n <= 64 ? stride*sizeof(double) : 0,
                        stream, pivots, nullptr);
    if (rc != CUDA_SUCCESS) return ffi::Error::Internal("MGE pivot launch failed");
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(MgeSolve, run,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>().Arg<F>().Arg<F>()
    .Ret<F>().Ret<F>().Ret<F>().Attr<float>("stabilizer"));
