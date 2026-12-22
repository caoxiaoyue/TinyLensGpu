#include <cuda.h>
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;
using F = ffi::Buffer<ffi::F32>;
using I = ffi::Buffer<ffi::S32>;
using Fo = ffi::ResultBuffer<ffi::F32>;
static CUfunction radK, binK, convolveK, horK, dcK;
#define INIT(expr) do { CUresult e = (expr); if (e != CUDA_SUCCESS) return int(e); } while (0)
extern "C" int init(const char *path) {
    CUcontext ctx, prev;
    CUdevice dev;
    CUmodule mod;
    INIT(cuInit(0));
    INIT(cuDeviceGet(&dev, 0));
    INIT(cuDevicePrimaryCtxRetain(&ctx, dev));
    INIT(cuCtxPushCurrent(ctx));
    int rc = [&]() -> int {
        INIT(cuModuleLoad(&mod, path));
        INIT(cuModuleGetFunction(&radK, mod, "ellipticalRadius"));
        INIT(cuModuleGetFunction(&binK, mod, "integrateLight"));
        INIT(cuModuleGetFunction(&convolveK, mod, "blurLight"));
        INIT(cuModuleGetFunction(&horK, mod, "blurRows"));
        INIT(cuModuleGetFunction(&dcK, mod, "blurResidual"));
        return 0;
    }();
    INIT(cuCtxPopCurrent(&prev));
    return rc;
}
#define CHECK(expr) if (!(expr)) return ffi::Error::InvalidArgument(#expr)
#define LAUNCH(fn,count,ny,threads,args) CHECK(cuLaunchKernel(fn, ((count)+threads-1)/threads, ny, batch, threads,1,1,0,stream,args,nullptr)==CUDA_SUCCESS)
static ffi::Error render(CUstream stream, F theta, F xy, I group, F psf, I indices, Fo z, Fo work,
                         int32_t width, int32_t groups, int32_t samples, int32_t kh, int32_t kw) {
    CHECK(groups > 0 && groups <= 64 && samples > 0 && samples <= 65536 && kh > 0 && kw > 0);
    CHECK(group.element_count() > 0 && group.element_count() <= 64 && width > 0);
    int m = group.element_count(), stride = 4*groups + m;
    CHECK(theta.element_count() % stride == 0 && theta.element_count()/stride <= 65535);
    CHECK(xy.element_count() % (2*samples) == 0 && xy.element_count() <= 2147483647);
    int batch = theta.element_count()/stride, rays = xy.element_count()/2, p = rays/samples;
    CHECK(p > 0 && p % width == 0 && indices.element_count() > 0 && indices.element_count() <= p);
    int n = indices.element_count();
    bool split = kh == 21 && kw == 21 && psf.element_count() == 882;
    CHECK(split || psf.element_count() == size_t(kh)*kw);
    CHECK(z->element_count() == size_t(batch)*2*m*n && work->element_count() <= 2147483647 &&
          work->element_count() == size_t(batch)*2*(groups*samples + (split ? 3 : 1)*m)*p);
    if (!batch) return ffi::Error::Success();
    auto th = theta.typed_data(), grid = xy.typed_data(), kernel = psf.typed_data();
    auto ids = indices.typed_data(), mapping = group.typed_data();
    auto out = z->typed_data();
    auto r = reinterpret_cast<double *>(work->typed_data()), v = r + batch*groups*rays;
    void *arg0[] = {&th,&grid,&r,&rays,&groups,&m};
    void *arg1[] = {&r,&th,&mapping,&v,&m,&p,&groups,&samples};
    LAUNCH(radK, rays, groups, 256, arg0);
    LAUNCH(binK, samples == 16 ? rays : p, m, 256, arg1);
    if (!split) {
        void *args[] = {&v,&kernel,&ids,&out,&m,&p,&width,&n,&kh,&kw};
        LAUNCH(convolveK, n, m, 128, args);
    } else {
        auto rows = v + batch*p*m;
        auto small = reinterpret_cast<float *>(rows + batch*p*m);
        void *arg3[] = {&v,&kernel,&rows,&small,&m,&p,&width};
        void *arg4[] = {&rows,&small,&kernel,&ids,&out,&m,&p,&width,&n};
        LAUNCH(horK, p, m, 128, arg3);
        LAUNCH(dcK, n, m, 128, arg4);
    }
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(Render, render,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<CUstream>>().Arg<F>().Arg<F>().Arg<I>().Arg<F>().Arg<I>()
    .Ret<F>().Ret<F>().Attr<int32_t>("width").Attr<int32_t>("groups").Attr<int32_t>("samples")
    .Attr<int32_t>("kh").Attr<int32_t>("kw"), {ffi::Traits::kCmdBufferCompatible});
