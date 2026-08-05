#pragma once

#include "common.h"
#include "logger.h"

#include <memory>
#include <string>
#include <vector>

struct TensorInfo {
    const char* name;
    int         nbDims = 0;
    int         dims[4] = {0, 0, 0, 0};  // max 4 dims
    size_t      nbytes  = 0;
    void*       devBuf  = nullptr;   // GPU buffer
    void*       hostBuf = nullptr;   // pinned host buffer
};

class TRTEngine {
public:
    explicit TRTEngine(const std::string& enginePath);
    ~TRTEngine();

    TRTEngine(const TRTEngine&) = delete;
    TRTEngine& operator=(const TRTEngine&) = delete;

    // Returns wall-clock inference time in ms.
    // After return, tensor(i).hostBuf points to output data.
    float infer(const float* hostInput);

    int batchSize()  const { return batchSize_; }
    int inputBytes() const { return inputBytes_; }

    int           numTensors() const { return (int)tensors_.size(); }
    const TensorInfo& tensor(int idx) const { return tensors_[idx]; }

private:
    void loadEngine(const std::string& path);
    void allocateBuffers();

    nvinfer1::ICudaEngine*       engine_   = nullptr;
    nvinfer1::IExecutionContext* context_  = nullptr;

    int batchSize_  = 1;
    int inputBytes_ = 0;

    std::vector<TensorInfo> tensors_;
    cudaStream_t stream_ = nullptr;
};
