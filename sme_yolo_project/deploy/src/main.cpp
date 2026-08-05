#include "detector.h"
#include <chrono>
#include <iostream>
#include <string>

int main(int argc, char** argv)
{
    if (argc < 3) {
        std::cout << "Usage:\n"
                  << "  " << argv[0] << " <engine.engine> <image.jpg> [out.jpg]\n"
                  << "  " << argv[0] << " <engine.engine> <image_dir/>    [out_dir/]\n";
        return 0;
    }

    std::string engine_path = argv[1];
    std::string input_path  = argv[2];
    std::string output_path = (argc >= 4) ? argv[3] : "";

    SmeYoloDetector detector(engine_path,
                             /*nc=*/6, /*reg_max=*/16, /*input_size=*/640,
                             0.25f, 0.45f);

    cv::Mat img = cv::imread(input_path);
    if (img.empty()) {
        std::cerr << "Failed to read image: " << input_path << std::endl;
        return 1;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    auto dets = detector.detect(img);
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "Inference: " << ms << " ms, detections: " << dets.size() << "\n";
    for (auto& d : dets) {
        std::string name = d.class_id < detector.class_names().size()
                         ? detector.class_names()[d.class_id] : "?";
        std::cout << "  " << name << " " << d.score << " ["
                  << d.x1 << "," << d.y1 << " - " << d.x2 << "," << d.y2 << "]\n";
    }

    if (!output_path.empty()) {
        detector.draw(img, dets);
        cv::imwrite(output_path, img);
        std::cout << "Saved: " << output_path << std::endl;
    }
    return 0;
}
