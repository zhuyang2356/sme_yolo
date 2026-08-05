#include "common.h"
#include "engine.h"
#include "preprocess.h"
#include "postprocess.h"
#include "config.h"

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <cstring>

using namespace std::chrono;

// ── Draw boxes ────────────────────────────────────────────────
static void draw_boxes(cv::Mat& img, const std::vector<BBox>& boxes) {
    static const cv::Scalar COLORS[] = {
        cv::Scalar(0, 255, 0),
        cv::Scalar(255, 0, 0),
        cv::Scalar(0, 0, 255),
        cv::Scalar(255, 255, 0),
        cv::Scalar(0, 255, 255),
        cv::Scalar(255, 0, 255),
    };

    for (const auto& b : boxes) {
        cv::rectangle(img,
            cv::Point(static_cast<int>(b.x1), static_cast<int>(b.y1)),
            cv::Point(static_cast<int>(b.x2), static_cast<int>(b.y2)),
            COLORS[b.class_id % 6], 2);

        std::string label = b.label + " " + std::to_string(b.confidence).substr(0, 4);
        int baseline = 0;
        cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        cv::rectangle(img,
            cv::Point(static_cast<int>(b.x1),
                      static_cast<int>(b.y1) - ts.height - baseline - 4),
            cv::Point(static_cast<int>(b.x1) + ts.width,
                      static_cast<int>(b.y1)),
            COLORS[b.class_id % 6], cv::FILLED);
        cv::putText(img, label,
            cv::Point(static_cast<int>(b.x1),
                      static_cast<int>(b.y1) - baseline - 2),
            cv::FONT_HERSHEY_SIMPLEX, 0.5,
            cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    }
}

// ── Inference pipeline ─────────────────────────────────────────
static InferenceResult run_inference(
    TRTEngine&    engine,
    const cv::Mat& img,
    float         conf_thresh,
    float         nms_thresh)
{
    auto t_pre = high_resolution_clock::now();

    // Letterbox resize
    cv::Mat padded;
    float scale;
    int padW, padH;
    letterbox_resize(img, padded, scale, padW, padH, INPUT_W, INPUT_H);

    // Preprocess batch → CHW float32 [0,1]
    std::vector<cv::Mat> batch = {padded};
    std::vector<float> inputBuffer(BATCH_SIZE * INPUT_C * INPUT_H * INPUT_W);
    preprocess_batch(batch, inputBuffer.data(), BATCH_SIZE, INPUT_W, INPUT_H);

    auto t_pre_end = high_resolution_clock::now();

    // TRT inference
    float infMs = engine.infer(inputBuffer.data());

    auto t_post = high_resolution_clock::now();

    // Post-process (uses engine's actual tensor shapes)
    std::vector<BBox> boxes = postprocess(
        engine,
        img.cols, img.rows,
        scale, padW, padH,
        conf_thresh, nms_thresh
    );

    auto t_end = high_resolution_clock::now();

    InferenceResult result;
    result.boxes          = std::move(boxes);
    result.preprocess_ms  = duration_cast<microseconds>(t_pre_end - t_pre).count() / 1000.f;
    result.inference_ms   = infMs;
    result.postprocess_ms = duration_cast<microseconds>(t_end - t_post).count() / 1000.f;
    return result;
}

// ── Usage ─────────────────────────────────────────────────────
static void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " [--image <path>] [--engine <path>] [--conf <0-1>] [--nms <0-1>]"
              << " [--save <out.png>] [--show]\n"
              << "Defaults:\n"
              << "  engine = " << ENGINE_PATH << "\n"
              << "  conf   = " << CONF_THRESHOLD << "\n"
              << "  nms    = " << NMS_IOU_THRESHOLD << "\n";
}

int main(int argc, char* argv[]) {
    std::string enginePath = ENGINE_PATH;
    std::string imagePath;
    std::string savePath;
    bool showResult = false;
    float conf_thresh = CONF_THRESHOLD;
    float nms_thresh  = NMS_IOU_THRESHOLD;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--engine" && i + 1 < argc)  enginePath = argv[++i];
        else if (a == "--image" && i + 1 < argc) imagePath = argv[++i];
        else if (a == "--conf"  && i + 1 < argc) conf_thresh = std::stof(argv[++i]);
        else if (a == "--nms"   && i + 1 < argc) nms_thresh  = std::stof(argv[++i]);
        else if (a == "--save"  && i + 1 < argc) { savePath = argv[++i]; showResult = true; }
        else if (a == "--show")  showResult = true;
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else imagePath = a;  // positional
    }

    if (imagePath.empty()) {
        std::cerr << "Error: no image specified.\n\n";
        print_usage(argv[0]);
        return 1;
    }

    // Load image
    cv::Mat img = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "[ERROR] Cannot load: " << imagePath << std::endl;
        return 1;
    }
    std::cout << "[INFO] Image: " << img.cols << "x" << img.rows << std::endl;

    // Load engine
    std::cout << "[INFO] Loading engine: " << enginePath << std::endl;
    TRTEngine engine(enginePath);

    // Run
    InferenceResult result = run_inference(engine, img, conf_thresh, nms_thresh);

    // Report
    std::cout << "\n========== Results ==========\n";
    std::cout << "Preprocess : " << result.preprocess_ms << " ms\n";
    std::cout << "Inference  : " << result.inference_ms  << " ms\n";
    std::cout << "Postprocess: " << result.postprocess_ms << " ms\n";
    std::cout << "Detections : " << result.boxes.size()  << "\n\n";

    for (const auto& b : result.boxes) {
        std::cout << "  [" << b.label << "] conf="
                  << b.confidence << "  box=("
                  << b.x1 << ", " << b.y1 << ", "
                  << b.x2 << ", " << b.y2 << ")\n";
    }

    // Visualize / save
    if (showResult) {
        cv::Mat vis = img.clone();
        draw_boxes(vis, result.boxes);
        if (!savePath.empty()) {
            if (!cv::imwrite(savePath, vis))
                std::cerr << "[ERROR] Cannot write: " << savePath << std::endl;
            else
                std::cout << "[INFO] Saved: " << savePath << std::endl;
        }
        // Only show window for real files
        if (imagePath.find("0") == std::string::npos) {
            cv::namedWindow("SME-YOLO TRT", cv::WINDOW_NORMAL);
            cv::imshow("SME-YOLO TRT", vis);
            std::cout << "\nPress any key to exit..." << std::endl;
            cv::waitKey(0);
        }
    }

    return 0;
}
