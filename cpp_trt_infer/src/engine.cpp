#include "engine.h"
#include "common.h"
#include "NvInferRuntime.h"
#include <fstream>
#include <vector>
#include <iostream>
#include <cstring>

TRTEngine::TRTEngine(const std::string& enginePath) {
    loadEngine(enginePath);
    allocateBuffers();

    cudaStreamCreate(&stream_);
    context_ = engine_->createExecutionContext();
    if (!context_) {
        std::cerr << "[TRT] Failed to create execution context" << std::endl;
        std::exit(EXIT_FAILURE);
    }
}

TRTEngine::~TRTEngine() {
    for (auto& t : tensors_) {
        if (t.devBuf)  cudaFree(t.devBuf);
        if (t.hostBuf) cudaFreeHost(t.hostBuf);
    }
    if (context_) delete context_;
    if (engine_)  delete engine_;
    if (stream_)  cudaStreamDestroy(stream_);
}

void TRTEngine::loadEngine(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.good()) {
        std::cerr << "[TRT] Cannot open engine file: " << path << std::endl;
        std::exit(EXIT_FAILURE);
    }

    file.seekg(0, std::ifstream::end);
    size_t size = static_cast<size_t>(file.tellg());
    file.seekg(0, std::ifstream::beg);

    std::vector<char> modelData(static_cast<size_t>(size));
    file.read(modelData.data(), size);
    file.close();

    nvinfer1::IRuntime* runtime = nvinfer1::createInferRuntime(getTRTLogger());
    if (!runtime) {
        std::cerr << "[TRT] Failed to create runtime" << std::endl;
        std::exit(EXIT_FAILURE);
    }

    engine_ = runtime->deserializeCudaEngine(modelData.data(), size);
    delete runtime;

    if (!engine_) {
        std::cerr << "[TRT] Failed to deserialize engine" << std::endl;
        std::exit(EXIT_FAILURE);
    }

    int nb = engine_->getNbIOTensors();
    std::cout << "[TRT] Engine loaded: " << path << std::endl;
    std::cout << "[TRT] Tensors: " << nb << std::endl;

    const char* inputName = engine_->getIOTensorName(0);
    nvinfer1::Dims idims = engine_->getTensorShape(inputName);
    batchSize_ = idims.d[0];
    std::cout << "[TRT] Input: " << inputName
              << "  batch=" << batchSize_ << std::endl;

    tensors_.resize(nb);
    for (int i = 0; i < nb; ++i) {
        const char* name = engine_->getIOTensorName(i);
        nvinfer1::Dims dims = engine_->getTensorShape(name);
        nvinfer1::DataType dtype = engine_->getTensorDataType(name);

        size_t vol = 1;
        for (int d = 0; d < dims.nbDims; ++d) {
            tensors_[i].dims[d] = dims.d[d];
            vol *= dims.d[d];
        }
        tensors_[i].nbDims = dims.nbDims;
        tensors_[i].name   = name;

        size_t elemBytes = (dtype == nvinfer1::DataType::kFLOAT) ? 4 : 2;
        tensors_[i].nbytes = vol * elemBytes;

        std::cout << "[TRT]  tensor[" << i << "] \"" << name << "\"  shape=[";
        for (int d = 0; d < dims.nbDims; ++d) {
            std::cout << dims.d[d] << (d < dims.nbDims - 1 ? "," : "");
        }
        std::cout << "]  " << vol << " elems  " << tensors_[i].nbytes << " B" << std::endl;

        if (i == 0) inputBytes_ = (int)tensors_[i].nbytes;
    }
}

void TRTEngine::allocateBuffers() {
    for (auto& t : tensors_) {
        CUDA_CHECK(cudaMalloc(&t.devBuf, t.nbytes));
        CUDA_CHECK(cudaMallocHost(&t.hostBuf, t.nbytes));
    }
}

float TRTEngine::infer(const float* hostInput) {
    // 1) Copy input CPU → GPU
    memcpy(tensors_[0].hostBuf, hostInput, tensors_[0].nbytes);
    CUDA_CHECK(cudaMemcpyAsync(
        tensors_[0].devBuf, tensors_[0].hostBuf,
        tensors_[0].nbytes, cudaMemcpyHostToDevice, stream_
    ));

    // 2) Set GPU buffer addresses for ALL tensors
    for (auto& t : tensors_) {
        context_->setTensorAddress(t.name, t.devBuf);
    }

    // 3) Execute + time
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0, stream_));

    bool ok = context_->enqueueV3(stream_);
    if (!ok) {
        std::cerr << "[TRT] enqueueV3 failed" << std::endl;
        std::exit(EXIT_FAILURE);
    }

    CUDA_CHECK(cudaEventRecord(t1, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    float wallMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&wallMs, t0, t1));
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));

    // 4) Copy outputs GPU → CPU (pinned host memory)
    for (int i = 1; i < (int)tensors_.size(); ++i) {
        CUDA_CHECK(cudaMemcpyAsync(
            tensors_[i].hostBuf, tensors_[i].devBuf,
            tensors_[i].nbytes, cudaMemcpyDeviceToHost, stream_
        ));
    }

    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return wallMs;
}
