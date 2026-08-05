#pragma once

static const char* PARAM_PATH = "pcb_v1.param";
static const char* MODEL_PATH = "pcb_v1.bin";
static const int INPUT_W = 640, INPUT_H = 640, INPUT_C = 3;
static const int NUM_CLASSES = 6;
static const int REG_MAX = 16;
static const int NO = REG_MAX * 4 + NUM_CLASSES;  // 70

// strides from large to small (corresponds to output0, output1, output2)
static const int STRIDE[3] = {8, 16, 32};

static const float CONF_THRESHOLD = 0.25f;
static const float NMS_IOU_THRESHOLD = 0.45f;

static const char* CLASS_NAMES[NUM_CLASSES] = {
    "Open", "Short", "Mousebite", "Spur", "Copper", "Pin-hole"
};
