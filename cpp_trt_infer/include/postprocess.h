#pragma once

#include "common.h"
#include "engine.h"
#include <vector>

// Post-process raw TensorRT outputs into BBox list.
//
// Strategy: query the engine for each output tensor's actual shape at runtime.
// We detect which output is which by matching dimensions:
//   - Largest H*W  → stride-4  output (FEAT0)
//   - Medium  H*W  → stride-8  output (FEAT1)
//   - Smallest H*W → stride-16 output (FEAT2)
//
// Arguments:
//   engine      — reference to the engine (for querying actual tensor shapes)
//   origW/H     — original image dimensions before letterbox
//   scale       — letterbox scale factor
//   padW/padH  — letterbox padding
//   conf_thresh — confidence threshold
//   nms_thresh  — NMS IoU threshold
std::vector<BBox> postprocess(
    const TRTEngine& engine,
    int   origW,
    int   origH,
    float scale,
    int   padW,
    int   padH,
    float conf_thresh,
    float nms_thresh
);
