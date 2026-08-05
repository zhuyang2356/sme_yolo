#pragma once

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <memory>
#include <string>
#include <vector>

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(nvinfer1::ILogger::Severity severity, const char* msg) noexcept override;
};

struct TrtIO {
    std::string name;
    nvinfer1::Dims dims;
    int   index;          // 0 / 1 ... (binding index)
    bool  is_input;
    int   data_size;      // 元素个数
    std::vector<int64_t> shape;  // [N,C,H,W] or [N, A, C]
};

class TrtEngine {
public:
    TrtEngine() = default;
    ~TrtEngine();

    /** 从 ONNX 构建并保存为 engine (.engine) */
    bool buildFromOnnx(const std::string& onnx_path,
                       const std::string& engine_path,
                       bool fp16 = true,
                       int  max_batch = 1);

    /** 从已存在的 .engine 文件加载 */
    bool loadEngine(const std::string& engine_path);

    /** 推理, 返回所有 binding 的 float 数据 (host) */
    std::vector<std::vector<float>> infer(const std::vector<float>& input);

    const std::vector<TrtIO>& inputs()  const { return inputs_; }
    const std::vector<TrtIO>& outputs() const { return outputs_; }

private:
    TrtLogger logger_;
    nvinfer1::IRuntime*      runtime_  = nullptr;
    nvinfer1::ICudaEngine*   engine_   = nullptr;
    nvinfer1::IExecutionContext* ctx_  = nullptr;

    std::vector<TrtIO> inputs_;
    std::vector<TrtIO> outputs_;

    void* d_input_  = nullptr;
    void* d_output_buffers_[16] = {nullptr};   // 多输出 buffer
};
