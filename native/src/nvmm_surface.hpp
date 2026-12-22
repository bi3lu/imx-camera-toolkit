#pragma once

class NvmmSurface {
public:
    NvmmSurface(
        const std::shared_ptr<CudaPrimaryContext>& owner,
        const py::object& gst_buffer,
        unsigned int expected_width,
        unsigned int expected_height)
        : NvmmSurface(owner) {
        if (!owner_) {
            throw std::invalid_argument("CUDA context owner is null");
        }
        if (!pyg_boxed_check(gst_buffer.ptr(), GST_TYPE_BUFFER)) {
            throw std::invalid_argument("object is not a boxed Gst.Buffer");
        }

        buffer_ = pyg_boxed_get(gst_buffer.ptr(), GstBuffer);
        if (buffer_ == nullptr) {
            throw std::invalid_argument("Gst.Buffer contains a null native pointer");
        }
        gst_buffer_ref(buffer_);

        if (!gst_buffer_map(buffer_, &map_info_, GST_MAP_READ)) {
            throw std::runtime_error("could not inspect the NVMM Gst.Buffer");
        }

        mapped_ = true;
        surface_ = reinterpret_cast<NvBufSurface*>(map_info_.data);

        if (surface_ == nullptr || surface_->numFilled < 1 ||
            surface_->surfaceList == nullptr) {
            throw std::runtime_error("Gst.Buffer does not contain NvBufSurface");
        }

        if (surface_->memType != NVBUF_MEM_SURFACE_ARRAY) {
            throw std::runtime_error("NvBufSurface is not SURFACE_ARRAY memory");
        }

        NvBufSurfaceParams& parameters = surface_->surfaceList[0];

        if (parameters.width != expected_width ||
            parameters.height != expected_height) {
            throw std::runtime_error("NvBufSurface dimensions do not match GpuFrame");
        }

        if (parameters.colorFormat != NVBUF_COLOR_FORMAT_NV12 &&
            parameters.colorFormat != NVBUF_COLOR_FORMAT_NV12_ER &&
            parameters.colorFormat != NVBUF_COLOR_FORMAT_NV12_709 &&
            parameters.colorFormat != NVBUF_COLOR_FORMAT_NV12_709_ER) {
            throw std::runtime_error("NvBufSurface is not an NV12 format");
        }
        if (parameters.colorFormat == NVBUF_COLOR_FORMAT_NV12_ER) {
            color_matrix_ = 1;
        } else if (parameters.colorFormat == NVBUF_COLOR_FORMAT_NV12_709) {
            color_matrix_ = 2;
        } else if (parameters.colorFormat == NVBUF_COLOR_FORMAT_NV12_709_ER) {
            color_matrix_ = 3;
        }

        if (NvBufSurfaceMapEglImage(surface_, 0) != 0) {
            throw std::runtime_error("NvBufSurfaceMapEglImage failed");
        }

        egl_mapped_ = true;

        auto image = static_cast<EGLImageKHR>(parameters.mappedAddr.eglImage);

        if (image == nullptr) {
            throw std::runtime_error("NvBufSurface returned no EGLImage");
        }

        check_driver(
            cuGraphicsEGLRegisterImage(
                &cuda_resource_,
                image,
                CU_GRAPHICS_MAP_RESOURCE_FLAGS_NONE),
            "cuGraphicsEGLRegisterImage");
        cuda_registered_ = true;
        check_driver(
            cuGraphicsResourceGetMappedEglFrame(
                &egl_frame_, cuda_resource_, 0, 0),
            "cuGraphicsResourceGetMappedEglFrame");

        if (egl_frame_.planeCount < 2) {
            throw std::runtime_error("CUDA EGL frame has fewer than two NV12 planes");
        }

        width_ = parameters.width;
        height_ = parameters.height;
        y_pitch_ = parameters.planeParams.pitch[0];
        uv_pitch_ = parameters.planeParams.pitch[1];

        if (y_pitch_ == 0) {
            y_pitch_ = egl_frame_.pitch;
        }

        if (uv_pitch_ == 0) {
            uv_pitch_ = y_pitch_;
        }

        if (egl_frame_.frameType == CU_EGL_FRAME_TYPE_ARRAY) {
            cudaResourceDesc y_description{};
            y_description.resType = cudaResourceTypeArray;
            y_description.res.array.array =
                reinterpret_cast<cudaArray_t>(egl_frame_.frame.pArray[0]);
            check_cuda(
                cudaCreateSurfaceObject(&y_surface_, &y_description),
                "cudaCreateSurfaceObject Y");

            cudaResourceDesc uv_description{};
            uv_description.resType = cudaResourceTypeArray;
            uv_description.res.array.array =
                reinterpret_cast<cudaArray_t>(egl_frame_.frame.pArray[1]);

            check_cuda(
                cudaCreateSurfaceObject(&uv_surface_, &uv_description),
                "cudaCreateSurfaceObject UV");
        } else if (egl_frame_.frameType != CU_EGL_FRAME_TYPE_PITCH) {
            throw std::runtime_error("unsupported CUDA EGL frame type");
        }
    }

    ~NvmmSurface() { cleanup(); }

    NvmmSurface(const NvmmSurface&) = delete;
    NvmmSurface& operator=(const NvmmSurface&) = delete;

    const CUeglFrame& frame() const { return egl_frame_; }
    unsigned int width() const { return width_; }
    unsigned int height() const { return height_; }
    unsigned int y_pitch() const { return y_pitch_; }
    unsigned int uv_pitch() const { return uv_pitch_; }
    cudaSurfaceObject_t y_surface() const { return y_surface_; }
    cudaSurfaceObject_t uv_surface() const { return uv_surface_; }
    int color_matrix() const { return color_matrix_; }

private:
    // Complete construction before acquiring resources so every throw runs cleanup.
    explicit NvmmSurface(const std::shared_ptr<CudaPrimaryContext>& owner)
        : owner_(owner) {}

    void cleanup() noexcept {
        if (cuda_registered_) {
            try {
                CudaContextGuard guard(owner_);

                if (uv_surface_ != 0) {
                    cudaDestroySurfaceObject(uv_surface_);
                    uv_surface_ = 0;
                }

                if (y_surface_ != 0) {
                    cudaDestroySurfaceObject(y_surface_);
                    y_surface_ = 0;
                }

                cuGraphicsUnregisterResource(cuda_resource_);
                cuda_resource_ = nullptr;
                cuda_registered_ = false;
            } catch (...) {
                // Destructors cannot propagate a context activation failure.
            }
        }

        if (egl_mapped_ && surface_ != nullptr) {
            NvBufSurfaceUnMapEglImage(surface_, 0);
            egl_mapped_ = false;
        }

        if (mapped_ && buffer_ != nullptr) {
            gst_buffer_unmap(buffer_, &map_info_);
            mapped_ = false;
        }

        if (buffer_ != nullptr) {
            gst_buffer_unref(buffer_);
            buffer_ = nullptr;
        }
    }

    std::shared_ptr<CudaPrimaryContext> owner_;
    GstBuffer* buffer_{nullptr};
    GstMapInfo map_info_ = GST_MAP_INFO_INIT;
    NvBufSurface* surface_{nullptr};
    CUgraphicsResource cuda_resource_{nullptr};
    CUeglFrame egl_frame_{};
    bool mapped_{false};
    bool egl_mapped_{false};
    bool cuda_registered_{false};
    unsigned int width_{0};
    unsigned int height_{0};
    unsigned int y_pitch_{0};
    unsigned int uv_pitch_{0};
    cudaSurfaceObject_t y_surface_{0};
    cudaSurfaceObject_t uv_surface_{0};
    int color_matrix_{0};
};
