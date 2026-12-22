// Exercise the production constructor with host doubles for JetPack handles.
#include <cassert>
#include <memory>
#include <stdexcept>
#include <string>

enum {
    GST_TYPE_BUFFER, GST_MAP_READ, NVBUF_MEM_SURFACE_ARRAY,
    NVBUF_COLOR_FORMAT_NV12, NVBUF_COLOR_FORMAT_NV12_ER,
    NVBUF_COLOR_FORMAT_NV12_709, NVBUF_COLOR_FORMAT_NV12_709_ER,
    CU_GRAPHICS_MAP_RESOURCE_FLAGS_NONE, CU_EGL_FRAME_TYPE_ARRAY,
    CU_EGL_FRAME_TYPE_PITCH, cudaResourceTypeArray
};
struct CudaPrimaryContext {};
struct CudaContextGuard {
    explicit CudaContextGuard(std::shared_ptr<CudaPrimaryContext>) {}
};
struct GstBuffer {};
struct NvBufSurfaceParams {
    unsigned width = 1280, height = 720;
    int colorFormat = NVBUF_COLOR_FORMAT_NV12;
    struct { void* eglImage; } mappedAddr;
    struct { unsigned pitch[2]; } planeParams;
};
struct NvBufSurface {
    int numFilled, memType;
    NvBufSurfaceParams* surfaceList;
};
struct GstMapInfo { void* data; };
#define GST_MAP_INFO_INIT {}
namespace py {
struct object {
    GstBuffer* buffer;
    GstBuffer* ptr() const { return buffer; }
};
}
bool pyg_boxed_check(GstBuffer*, int) { return true; }
#define pyg_boxed_get(ptr, type) (ptr)
using EGLImageKHR = void*;
using CUgraphicsResource = void*;
using cudaSurfaceObject_t = int;
using cudaArray_t = void*;
struct CUeglFrame {
    unsigned planeCount = 2, pitch = 1280;
    int frameType = CU_EGL_FRAME_TYPE_ARRAY;
    struct { void* pArray[2]; } frame;
};
struct cudaResourceDesc {
    int resType;
    struct { struct { cudaArray_t array; } array; } res;
};

std::string released;
std::string failure;
NvBufSurfaceParams params{};
NvBufSurface descriptor{1, NVBUF_MEM_SURFACE_ARRAY, &params};
void gst_buffer_ref(GstBuffer*) {}
void gst_buffer_unref(GstBuffer*) { released += " unref"; }
bool gst_buffer_map(GstBuffer*, GstMapInfo* info, int) {
    info->data = &descriptor;
    return failure != "map";
}
void gst_buffer_unmap(GstBuffer*, GstMapInfo*) { released += " unmap"; }
int NvBufSurfaceMapEglImage(NvBufSurface*, int) {
    params.mappedAddr.eglImage = &params;
    return failure == "egl";
}
void NvBufSurfaceUnMapEglImage(NvBufSurface*, int) { released += " egl"; }
int cuGraphicsEGLRegisterImage(CUgraphicsResource*, void*, int) {
    return failure == "register";
}
void cuGraphicsUnregisterResource(CUgraphicsResource) { released += " unregister"; }
int cuGraphicsResourceGetMappedEglFrame(CUeglFrame* frame, CUgraphicsResource, int, int) {
    frame->frame.pArray[0] = &params;
    return failure == "frame";
}
int cudaCreateSurfaceObject(int* handle, cudaResourceDesc* desc) {
    const bool y = desc->res.array.array == &params;
    if (failure == (y ? "Y" : "UV")) return 1;
    *handle = y ? 1 : 2;
    return 0;
}
void cudaDestroySurfaceObject(int handle) { released += handle == 1 ? " Y" : " UV"; }
void check_driver(int error, const char* operation) {
    if (error) throw std::runtime_error(operation);
}
void check_cuda(int error, const char* operation) { check_driver(error, operation); }

#include "nvmm_surface.hpp"

void verify(const char* stage, const char* expected) {
    failure = stage;
    released.clear();
    GstBuffer buffer;
    try {
        NvmmSurface surface(std::make_shared<CudaPrimaryContext>(), {&buffer}, 1280, 720);
        assert(failure.empty());
    } catch (const std::runtime_error&) {
        assert(!failure.empty());
    }
    assert(released == expected);
}

int main() {
    verify("map", " unref");
    verify("egl", " unmap unref");
    verify("register", " egl unmap unref");
    verify("frame", " unregister egl unmap unref");
    verify("Y", " unregister egl unmap unref");
    verify("UV", " Y unregister egl unmap unref");
    verify("", " UV Y unregister egl unmap unref");
}
