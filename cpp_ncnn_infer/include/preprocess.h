#pragma once
#include <opencv2/opencv.hpp>
#include <ncnn/net.h>

void letterbox_resize(const cv::Mat& img, cv::Mat& out,
                     float& scale, int& padW, int& padH,
                     int targetW, int targetH);

void convert_to_ncnn_mat(const cv::Mat& padded, ncnn::Mat& out, int W, int H);
