#pragma once

// Engine file
static const char* ENGINE_PATH = "../sme_yolo_project/exported_models/sme_yolo.engine";

// Input image
static const int INPUT_W = 640;
static const int INPUT_H = 640;
static const int INPUT_C = 3;
static const int BATCH_SIZE = 1;

// Model output
static const int NUM_CLASSES = 6;
static const int REG_MAX    = 16;   // DFL distribution bins
static const int NO         = REG_MAX * 4 + NUM_CLASSES;  // 70

// Strides match SMEYOLO Detect strides (8, 16, 32)
static const int STRIDE0 = 8;
static const int STRIDE1 = 16;
static const int STRIDE2 = 32;

// Feature map sizes at stride-8/16/32 for 640x640 input
static const int FEAT0_H = INPUT_H / STRIDE0;   // 80
static const int FEAT0_W = INPUT_W / STRIDE0;   // 80
static const int FEAT1_H = INPUT_H / STRIDE1;    // 40
static const int FEAT1_W = INPUT_W / STRIDE1;    // 40
static const int FEAT2_H = INPUT_H / STRIDE2;   // 20
static const int FEAT2_W = INPUT_W / STRIDE2;    // 20

// Preprocessing: BGR->RGB, /255.0 (no ImageNet mean subtraction)
static const float NORM_MEAN[3] = {0.0f, 0.0f, 0.0f};
static const float NORM_STD[3]  = {1.0f/255.0f, 1.0f/255.0f, 1.0f/255.0f};

// Inference parameters
static const float CONF_THRESHOLD = 0.25f;
static const float NMS_IOU_THRESHOLD = 0.45f;

// PCB defect class names (6 classes)
static const char* CLASS_NAMES[NUM_CLASSES] = {
    "Open",
    "Short",
    "Mousebite",
    "Spur",
    "Copper",
    "Pin-hole"
};
