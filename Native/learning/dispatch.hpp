#pragma once
// Small C++20 runtime for native study kernels. Buffers are owned by a device,
// visible on the host only between completed submissions.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#if defined(__APPLE__)
#include <objc/message.h>
#include <objc/runtime.h>
extern "C" id MTLCreateSystemDefaultDevice();
#elif defined(SB_CUDA)
#include <cuda.h>
#include <nvrtc.h>
#endif

namespace sbx::compute {
inline std::string readSource(const std::filesystem::path &path) {
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("missing kernel " + path.string());
    return std::string(std::istreambuf_iterator<char>(in), {}) + "\n";
}
struct Handle {
#if defined(__APPLE__)
    id ptr;
#elif defined(SB_CUDA)
    CUdeviceptr ptr;
#else
    void *ptr;
#endif
};
template <typename T> struct Buffer {
    Handle handle;
    T *data;
    size_t size;
    T &operator[](size_t i) const { return data[i]; }
    std::span<T> span() const { return {data, size}; }
};
#ifdef __APPLE__
template <typename R = id, typename... T> R msg(id object, const char *sel, T... args) {
    return reinterpret_cast<R (*)(id, SEL, T...)>(objc_msgSend)(object, sel_registerName(sel), args...);
}
inline id make(const char *name) {
    return msg((id)objc_getClass(name), "new");
}
inline id ns(const std::string &s) {
    return msg((id)objc_getClass("NSString"), "stringWithUTF8String:", s.c_str());
}
inline std::string describe(id x) {
    return x ? msg<const char *>(msg(x, "description"), "UTF8String") : "no error detail";
}
struct Grid {
    size_t x, y, z;
};
#elif defined(SB_CUDA)
inline void cudaCheck(CUresult status) {
    if (status == CUDA_SUCCESS)
        return;
    const char *error = nullptr;
    cuGetErrorString(status, &error);
    throw std::runtime_error(error ? error : "CUDA driver error");
}
inline void compilerCheck(nvrtcResult status) {
    if (status != NVRTC_SUCCESS)
        throw std::runtime_error(nvrtcGetErrorString(status));
}
#endif
class Device {
#ifdef __APPLE__
    id pool_ = make("NSAutoreleasePool");
    id device_ = MTLCreateSystemDefaultDevice(), queue_ = msg(device_, "newCommandQueue");
    id library_ = nullptr, batchPool_ = nullptr, list_ = nullptr, encoder_ = nullptr;
    std::map<std::string, id> cache_;
    template <typename T> void bind(Buffer<T> x, size_t at) {
        msg<void>(encoder_, "setBuffer:offset:atIndex:", x.handle.ptr, size_t(0), at);
    }
    void bind(std::uint32_t n, size_t at) {
        msg<void>(encoder_, "setBytes:length:atIndex:", &n, sizeof(n), at);
    }
#elif defined(SB_CUDA)
    CUdevice device_{};
    CUcontext ctx_{};
    CUmodule module_{};
    CUstream stream_{};
    std::map<std::string, CUfunction> cache_;
    template <typename T> static void *argument(Buffer<T> &b) { return &b.handle.ptr; }
    static void *argument(std::uint32_t &n) { return &n; }
#endif
    std::vector<Handle> buffers_;
    bool active_ = false;

  public:
    std::string name;
    size_t allocated = 0;
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    explicit Device(const std::string &source) {
#ifdef __APPLE__
        if (!device_ || !queue_)
            throw std::runtime_error("Metal unavailable");
        name = describe(msg(device_, "name"));
        id err = nullptr, opts = make("MTLCompileOptions");
        msg<void>(opts, "setLanguageVersion:", size_t(4 << 16));
        msg<void>(opts, "setMathMode:", size_t(0));
        msg<void>(opts, "setMathFloatingPointFunctions:", size_t(1));
        library_ = msg(device_, "newLibraryWithSource:options:error:", ns(source), opts, &err);
        msg<void>(opts, "release");
        if (!library_)
            throw std::runtime_error(describe(err));
#elif defined(SB_CUDA)
        cudaCheck(cuInit(0));
        cudaCheck(cuDeviceGet(&device_, 0));
        cudaCheck(cuDevicePrimaryCtxRetain(&ctx_, device_));
        cudaCheck(cuCtxSetCurrent(ctx_));
        cudaCheck(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING));
        int major, minor;
        cudaCheck(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device_));
        cudaCheck(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device_));
        char model[128] = {};
        cudaCheck(cuDeviceGetName(model, sizeof model, device_));
        name = model;
        std::string arch = "--gpu-architecture=compute_" + std::to_string(10 * major + minor);
        const char *options[] = {arch.c_str(), "--std=c++17", "--fmad=false",
                                 "--device-as-default-execution-space"};
        nvrtcProgram prog{};
        compilerCheck(nvrtcCreateProgram(&prog, source.c_str(), "sb.cu", 0, nullptr, nullptr));
        auto status = nvrtcCompileProgram(prog, int(std::size(options)), options);
        if (status != NVRTC_SUCCESS) {
            size_t n = 0;
            nvrtcGetProgramLogSize(prog, &n);
            std::vector<char> log(n + 1);
            nvrtcGetProgramLog(prog, log.data());
            nvrtcDestroyProgram(&prog);
            throw std::runtime_error(log.data());
        }
        size_t n = 0;
        compilerCheck(nvrtcGetPTXSize(prog, &n));
        std::vector<char> ptx(n);
        compilerCheck(nvrtcGetPTX(prog, ptx.data()));
        compilerCheck(nvrtcDestroyProgram(&prog));
        cudaCheck(cuModuleLoadData(&module_, ptx.data()));
#else
        (void)source;
        throw std::runtime_error("build with Metal or CUDA to run device kernels");
#endif
    }
    ~Device() {
#ifdef __APPLE__
        if (active_) {
            msg<void>(encoder_, "endEncoding");
            msg<void>(batchPool_, "drain");
        }
        for (auto b : buffers_)
            msg<void>(b.ptr, "release");
        for (auto &[_, p] : cache_)
            msg<void>(p, "release");
        msg<void>(library_, "release");
        msg<void>(queue_, "release");
        msg<void>(device_, "release");
        msg<void>(pool_, "drain");
#elif defined(SB_CUDA)
        cuStreamSynchronize(stream_);
        for (auto b : buffers_)
            cuMemFree(b.ptr);
        cuModuleUnload(module_);
        cuStreamDestroy(stream_);
        cuDevicePrimaryCtxRelease(device_);
#endif
    }
    template <class T> Buffer<T> allocate(size_t count) {
        static_assert(std::is_trivially_copyable_v<T>);
        if (!count || count > SIZE_MAX / sizeof(T))
            throw std::runtime_error("invalid buffer length");
        size_t n = count * sizeof(T);
        Handle h{};
        T *view = nullptr;
#ifdef __APPLE__
        h.ptr = msg(device_, "newBufferWithLength:options:", n, size_t(0));
        if (!h.ptr)
            throw std::runtime_error("Metal allocation " + std::to_string(n));
        view = msg<T *>(h.ptr, "contents");
#elif defined(SB_CUDA)
        cudaCheck(cuMemAllocManaged(&h.ptr, n, CU_MEM_ATTACH_GLOBAL));
        view = reinterpret_cast<T *>(h.ptr);
#else
        throw std::runtime_error("missing GPU");
#endif
        buffers_.push_back(h);
        allocated += n;
        return {h, view, count};
    }
    void begin() {
        if (active_)
            throw std::runtime_error("double begin");
#ifdef __APPLE__
        batchPool_ = make("NSAutoreleasePool");
        list_ = msg(queue_, "commandBuffer");
        encoder_ = msg(list_, "computeCommandEncoder");
#endif
        active_ = true;
    }
    template <typename... Args> void run(const std::string &kernel, size_t count, size_t group, Args... args) {
        if (!active_ || !count || !group || count % group)
            throw std::runtime_error("invalid dispatch " + kernel);
#ifdef __APPLE__
        auto &prog = cache_[kernel];
        if (!prog) {
            id fn = msg(library_, "newFunctionWithName:", ns(kernel));
            if (!fn)
                throw std::runtime_error("missing entry " + kernel);
            id err = nullptr;
            prog = msg(device_, "newComputePipelineStateWithFunction:error:", fn, &err);
            msg<void>(fn, "release");
            if (!prog)
                throw std::runtime_error(describe(err));
        }
        msg<void>(encoder_, "setComputePipelineState:", prog);
        size_t i = 0;
        (bind(args, i++), ...);
        msg<void>(encoder_, "dispatchThreadgroups:threadsPerThreadgroup:", Grid{count / group, 1, 1},
                  Grid{group, 1, 1});
#elif defined(SB_CUDA)
        auto &prog = cache_[kernel];
        if (!prog)
            cudaCheck(cuModuleGetFunction(&prog, module_, kernel.c_str()));
        void *a[] = {argument(args)...};
        cudaCheck(
            cuLaunchKernel(prog, unsigned(count / group), 1, 1, unsigned(group), 1, 1, 0, stream_, a, nullptr));
#else
        ((void)args, ...);
#endif
    }
    void finish() {
        if (!active_)
            throw std::runtime_error("missing begin");
#ifdef __APPLE__
        msg<void>(encoder_, "endEncoding");
        msg<void>(list_, "commit");
        msg<void>(list_, "waitUntilCompleted");
        id error = msg(list_, "error");
        std::string report = error ? describe(error) : "";
        msg<void>(batchPool_, "drain");
        batchPool_ = nullptr;
        active_ = false;
        if (!report.empty())
            throw std::runtime_error(report);
#elif defined(SB_CUDA)
        cudaCheck(cuStreamSynchronize(stream_));
        active_ = false;
#endif
    }
};
} // namespace sbx::compute
