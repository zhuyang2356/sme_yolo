#include "ncnn_engine.h"
#include <iostream>
#include <opencv2/opencv.hpp>
#include <cstring>

void draw_boxes(cv::Mat& img, const std::vector<BBox>& boxes) {
    static const cv::Scalar colors[] = {
        cv::Scalar(255, 0, 0),    // Open - Blue
        cv::Scalar(0, 255, 0),    // Short - Green
        cv::Scalar(0, 0, 255),    // Mousebite - Red
        cv::Scalar(255, 255, 0),  // Spur - Cyan
        cv::Scalar(255, 0, 255),  // Copper - Magenta
        cv::Scalar(0, 255, 255)   // Pin-hole - Yellow
    };

    for (const auto& b : boxes) {
        cv::rectangle(img,
                      cv::Point(b.x1, b.y1),
                      cv::Point(b.x2, b.y2),
                      colors[b.class_id % 6], 2);

        std::string label = b.label + " " + std::to_string(b.confidence).substr(0, 4);
        int baseline;
        cv::Size textSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        cv::rectangle(img,
                      cv::Point(b.x1, b.y1 - textSize.height - 5),
                      cv::Point(b.x1 + textSize.width, b.y1),
                      colors[b.class_id % 6], -1);
        cv::putText(img, label,
                   cv::Point(b.x1, b.y1 - 5),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5,
                   cv::Scalar(255, 255, 255), 1);
    }
}

int main(int argc, char* argv[]) {
    std::string paramPath = PARAM_PATH;
    std::string modelPath = MODEL_PATH;
    std::string imagePath;
    std::string savePath;
    bool showResult = false;
    float conf_thresh = CONF_THRESHOLD;
    float nms_thresh = NMS_IOU_THRESHOLD;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--param") == 0 && i + 1 < argc) {
            paramPath = argv[++i];
        } else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            modelPath = argv[++i];
        } else if (strcmp(argv[i], "--image") == 0 && i + 1 < argc) {
            imagePath = argv[++i];
        } else if (strcmp(argv[i], "--save") == 0 && i + 1 < argc) {
            savePath = argv[++i];
        } else if (strcmp(argv[i], "--conf") == 0 && i + 1 < argc) {
            conf_thresh = atof(argv[++i]);
        } else if (strcmp(argv[i], "--nms") == 0 && i + 1 < argc) {
            nms_thresh = atof(argv[++i]);
        } else if (strcmp(argv[i], "--show") == 0) {
            showResult = true;
        } else if (strcmp(argv[i], "--help") == 0) {
            std::cout << "Usage: " << argv[0] << " [options]\n"
                      << "Options:\n"
                      << "  --param <file>   Model param file (default: " << paramPath << ")\n"
                      << "  --model <file>   Model bin file (default: " << modelPath << ")\n"
                      << "  --image <file>   Input image file (required)\n"
                      << "  --save <file>    Output image file\n"
                      << "  --conf <float>   Confidence threshold (default: " << conf_thresh << ")\n"
                      << "  --nms <float>    NMS IoU threshold (default: " << nms_thresh << ")\n"
                      << "  --show           Display result image\n"
                      << "  --help           Show this help message\n";
            return 0;
        }
    }

    if (imagePath.empty()) {
        std::cerr << "Error: --image is required\n"
                  << "Usage: " << argv[0] << " --image <image_file> [--param <param>] [--model <bin>] [--conf 0.25] [--nms 0.45] [--save <output>] [--show]\n";
        return -1;
    }

    cv::Mat img = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "[ERROR] Cannot load image: " << imagePath << std::endl;
        return -1;
    }

    std::cout << "[INFO] Image: " << img.cols << "x" << img.rows << std::endl;
    std::cout << "[INFO] Loading model from " << paramPath << " and " << modelPath << std::endl;

    NCNNEngine engine(paramPath, modelPath);
    std::cout << "[INFO] Model input size: " << engine.getInputWidth() << "x" << engine.getInputHeight() << std::endl;

    InferenceResult result = engine.infer(img, conf_thresh, nms_thresh);

    std::cout << "\n========== Results ==========\n";
    std::cout << "Preprocess : " << result.preprocess_ms << " ms\n";
    std::cout << "Inference  : " << result.inference_ms  << " ms\n";
    std::cout << "Postprocess: " << result.postprocess_ms << " ms\n";
    std::cout << "Total      : " << (result.preprocess_ms + result.inference_ms + result.postprocess_ms) << " ms\n";
    std::cout << "Detections : " << result.boxes.size()  << "\n\n";

    for (const auto& b : result.boxes) {
        std::cout << "  [" << b.label << "] conf=" << b.confidence
                  << "  box=(" << b.x1 << ", " << b.y1 << ", "
                  << b.x2 << ", " << b.y2 << ")\n";
    }

    // Visualization
    if (!savePath.empty() || showResult) {
        cv::Mat vis = img.clone();
        draw_boxes(vis, result.boxes);

        if (!savePath.empty()) {
            if (cv::imwrite(savePath, vis)) {
                std::cout << "\n[Saved] " << savePath << std::endl;
            } else {
                std::cerr << "[ERROR] Failed to save: " << savePath << std::endl;
            }
        }

        if (showResult) {
            cv::imshow("SME-YOLO NCNN Result", vis);
            cv::waitKey(0);
        }
    }

    std::cout << "\n[Done]" << std::endl;
    return 0;
}
