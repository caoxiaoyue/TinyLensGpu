// All grid barriers run inside a cooperative launch. Occupancy determines
// how many systems can safely reside on the device at once.
#include <cuda.h>
#include <algorithm>
#include <cstdint>
#include <string>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using F = ffi::Buffer<ffi::F32>;
using Fo = ffi::ResultBuffer<ffi::F32>;
static CUmodule mod;
static CUcontext ctx;
static CUfunction kernels[3];
static int available[3];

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
        int sm, coop;
        INIT(cuDeviceGetAttribute(&sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
        INIT(cuDeviceGetAttribute(&coop, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, dev));
        const char *names[] = {"run8x8", "run2x8", "paired900"};
        for (int j = 0; j < 3; j++) {
            INIT(cuModuleGetFunction(&kernels[j], mod, names[j]));
            int active = 0;
            INIT(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernels[j], 256, 0));
            available[j] = coop ? active * sm : 0;
        }
        return 0;
    }();
    CUcontext prev;
    INIT(cuCtxPopCurrent(&prev));
    return rc;
}
extern "C" int capacity(int n) {
    if (n <= 0 || n > 1024 || n % 4)
        return 0;
    return available[n <= 256] / ((n + 7) / 8);
}
#define CHECK(expr)                                                                                        \
    if (!(expr))                                                                                           \
    return ffi::Error::InvalidArgument(#expr)
#define BIND ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>()
#define CB {ffi::Traits::kCmdBufferCompatible}
static ffi::Error solve(CUstream stream, F H, F c, F scale, Fo out, int steps) {
    CHECK(c.dimensions().size() > 0);
    int n = c.dimensions().back();
    CHECK(capacity(n) > 0 && steps >= 2 && steps <= 256 && H.element_count() <= 2147483647);
    CHECK(H.element_count() == c.element_count() * n && c.element_count() == scale.element_count() &&
          out->element_count() == 4 * c.element_count());
    int batch = c.element_count() / n;
    // Sixteen lanes per row pack more systems for the experiment's 30x30 grid.
    int kind = n <= 256;
    if (n == 900 && batch >= 3 && available[2] / 57 > capacity(n))
        kind = 2;
    int width = kind == 2 ? 16 : 8, blocks = (n + width - 1) / width;
    int limit = available[kind] / blocks;
    CHECK(limit > 0);
    for (int j = 0; j < batch; j += limit) {
        auto a = H.typed_data() + j * n * n, r = c.typed_data() + j * n, d = scale.typed_data() + j * n,
             u = out->typed_data() + j * n * 4;
        int systems = std::min(limit, batch - j);
        void *args[] = {&a, &r, &d, &u, &n, &steps};
        CUresult e =
            cuLaunchCooperativeKernel(kernels[kind], blocks, systems, 1, 256, 1, 1, 0, stream, args);
        if (e != CUDA_SUCCESS) {
            const char *msg = "";
            cuGetErrorString(e, &msg);
            return ffi::Error::Internal(msg);
        }
    }
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(Resident, solve,
                              BIND.Arg<F>().Arg<F>().Arg<F>().Ret<F>().Attr<int32_t>("steps"), CB);
