#include "trt_engine.h"

#include <NvInferRuntime.h>
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <stdexcept>

void TrtLogger::log(nvinfer1::ILogger::Severity severity, const char* msg) noexcept
{
    if (severity <= nvinfer1::ILogger::Severity::kWARNING)
        std::cout << "[TRT] " << msg << std::endl;
}

TrtEngine::~TrtEngine()
{
    if (d_input_) { cudaFree(d_input_); d_input_ = nullptr; }
    for (auto& p : d_output_buffers_) {
        if (p) { cudaFree(p); p = nullptr; }
    }
    delete ctx_; ctx_ = nullptr;
    delete engine_; engine_ = nullptr;
    delete runtime_; runtime_ = nullptr;
}

static size_t volume(const nvinfer1::Dims& d)
{
    size_t v = 1;
    for (int i = 0; i < d.nbDims; ++i) v *= d.d[i];
    return v;
}

bool TrtEngine::buildFromOnnx(const std::string& onnx_path,
                              const std::string& engine_path,
                              bool fp16, int max_batch)
{
    auto builder = std::unique_ptr<nvinfer1::IBuilder>(
        nvinfer1::createInferBuilder(logger_));
    if (!builder) { std::cerr << "createInferBuilder failed\n"; return false; }

    const auto explicitBatch =
        1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);

    auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(
        builder->createNetworkV2(explicitBatch));

    auto parser = std::unique_ptr<nvonnxparser::IParser>(
        nvonnxparser::createParser(*network, logger_));

    if (!parser->parseFromFile(onnx_path.c_str(),
                               static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        std::cerr << "ONNX parse failed: " << onnx_path << std::endl;
        return false;
    }

    auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);  // 1 GB

    if (fp16) config->setFlag(nvinfer1::BuilderFlag::kFP16);

    auto plan = std::unique_ptr<nvinfer1::IHostMemory>(
        builder->buildSerializedNetwork(*network, *config));
    if (!plan) { std::cerr << "buildSerializedNetwork failed\n"; return false; }

    // 存盘
    std::ofstream ofs(engine_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(plan->data()), plan->size());
    ofs.close();
    std::cout << "TRT engine saved: " << engine_path
              << " (" << plan->size() / (1024 * 1024) << " MB)" << std::endl;
    return true;
}

bool TrtEngine::loadEngine(const std::string& engine_path)
{
    std::ifstream ifs(engine_path, std::ios::binary);
    if (!ifs) { std::cerr << "open engine failed: " << engine_path << std::endl; return false; }
    ifs.seekg(0, std::ios::end);
    size_t sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<char> buf(sz);
    ifs.read(buf.data(), sz);
    ifs.close();

    runtime_ = nvinfer1::createInferRuntime(logger_);
    if (!runtime_) return false;

    engine_ = runtime_->deserializeCudaEngine(buf.data(), buf.size());
    if (!engine_) { std::cerr << "deserializeCudaEngine failed\n"; return false; }

    ctx_ = engine_->createExecutionContext();
    if (!ctx_) return false;

    // 收集 binding 信息
    int n = engine_->getNbIOTensors();
    for (int i = 0; i < n; ++i) {
        const char* name = engine_->getIOTensorName(i);
        auto mode = engine_->getTensorIOMode(name);
        nvinfer1::Dims dims = engine_->getTensorShape(name);
        TrtIO io;
        io.name = name;
        io.dims = dims;
        io.index = i;
        io.is_input = (mode == nvinfer1::TensorIOMode::kINPUT);
        io.data_size = static_cast<int>(volume(dims));
        for (int j = 0; j < dims.nbDims; ++j) io.shape.push_back(dims.d[j]);

        if (io.is_input) {
            inputs_.push_back(io);
            cudaMalloc(&d_input_, io.data_size * sizeof(float));
        } else {
            outputs_.push_back(io);
            cudaMalloc(&d_output_buffers_[i], io.data_size * sizeof(float));
        }
    }

    std::cout << "Engine loaded: " << engine_path << std::endl;
    std::cout << "  Inputs : " << inputs_.size() << "\n";
    for (auto& io : inputs_)  std::cout << "    " << io.name << " " << io.shape.size()
                                          << "D -> " << io.data_size << "\n";
    std::cout << "  Outputs: " << outputs_.size() << "\n";
    for (auto& io : outputs_) std::cout << "    " << io.name << " " << io.shape.size()
                                          << "D -> " << io.data_size << "\n";
    return true;
}

std::vector<std::vector<float>> TrtEngine::infer(const std::vector<float>& input)
{
    std::vector<std::vector<float>> result(outputs_.size());

    // 1) H2D 输入
    cudaMemcpy(d_input_, input.data(), input.size() * sizeof(float),
               cudaMemcpyHostToDevice);

    // 2) 设置 binding 地址
    std::vector<void*> bindings(engine_->getNbIOTensors(), nullptr);
    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* name = engine_->getIOTensorName(i);
        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
            bindings[i] = d_input_;
        else
            bindings[i] = d_output_buffers_[i];
    }

    // 3) execute
    bool ok = ctx_->executeV2(bindings.data());
    if (!ok) throw std::runtime_error("TRT executeV2 failed");

    // 4) D2H 输出
    for (size_t i = 0; i < outputs_.size(); ++i) {
        result[i].resize(outputs_[i].data_size);
        cudaMemcpy(result[i].data(), d_output_buffers_[i],
                   outputs_[i].data_size * sizeof(float),
                   cudaMemcpyDeviceToHost);
    }
    return result;
}
