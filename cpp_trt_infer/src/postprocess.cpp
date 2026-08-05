#include "postprocess.h"
#include "config.h"
#include <algorithm>
#include <cmath>

namespace {

// ── 1. DFL softmax + projection ────────────────────────────────
// reg_pred : [4*REG_MAX] raw logits, channels are INTERLEAVED: [c0,c1,c2,c3, c0,c1,c2,c3, ...]
// layout   : [C=NO, H, W]  where C = 4*REG_MAX + NC
inline void dfl_decode_interleaved(
    const float* chan_data,
    int          featH,
    int          featW,
    int          reg_max,
    float*       dist_out) noexcept
{
    float exp_sum[4] = {0.f, 0.f, 0.f, 0.f};

    for (int j = 0; j < 4; ++j) {
        for (int k = 0; k < reg_max; ++k) {
            float v = chan_data[j * reg_max + k];
            exp_sum[j] += std::exp(v);
        }
    }

    for (int j = 0; j < 4; ++j) {
        float acc = 0.f;
        float es  = exp_sum[j];
        if (es > 0.f) {
            for (int k = 0; k < reg_max; ++k) {
                float p = std::exp(chan_data[j * reg_max + k]) / es;
                acc += p * static_cast<float>(k);
            }
        }
        dist_out[j] = acc;
    }
}

// ── 2. Clip xyxy box ──────────────────────────────────────────
inline void clip_box(float& x1, float& y1, float& x2, float& y2,
                     int imgW, int imgH) {
    x1 = std::max(0.f,   std::min(x1, static_cast<float>(imgW)));
    y1 = std::max(0.f,   std::min(y1, static_cast<float>(imgH)));
    x2 = std::max(0.f,   std::min(x2, static_cast<float>(imgW)));
    y2 = std::max(0.f,   std::min(y2, static_cast<float>(imgH)));
}

// ── 3. IoU (xyxy) ─────────────────────────────────────────────
inline float box_iou_xyxy(
    float x1, float y1, float x2, float y2,
    float X1, float Y1, float X2, float Y2) noexcept
{
    float ix1 = std::max(x1, X1);
    float iy1 = std::max(y1, Y1);
    float ix2 = std::min(x2, X2);
    float iy2 = std::min(y2, Y2);
    float iw = std::max(0.f, ix2 - ix1);
    float ih = std::max(0.f, iy2 - iy1);
    float inter = iw * ih;
    float a = (x2 - x1) * (y2 - y1);
    float b = (X2 - X1) * (Y2 - Y1);
    float uni = a + b - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

// ── 4. Raw detection struct ────────────────────────────────────
struct RawDet {
    float x1, y1, x2, y2;
    float conf;
    int   cls;
};

// ── 5. Decode one feature map ─────────────────────────────────
// feat : [C=NO, H, W]  float data
// H, W : feature map height/width
// stride: pixels per grid cell
// conf_thresh: confidence threshold
// out: vector to collect detections
// origW/H, scale, padW/padH: coordinate remapping params
void decode_feat(
    const float* feat,
    int          featH,
    int          featW,
    int          stride,
    float        conf_thresh,
    std::vector<RawDet>& out,
    int          origW,
    int          origH,
    float        scale,
    int          padW,
    int          padH) noexcept
{
    const int cls_offset = REG_MAX * 4;  // channels 0..63 = DFL, 64..69 = classes

    for (int gy = 0; gy < featH; ++gy) {
        for (int gx = 0; gx < featW; ++gx) {
            int slot = gy * featW + gx;

            // ── Best class ────────────────────────────────────
            float best_conf = 0.f;
            int   best_cls = 0;
            for (int c = 0; c < NUM_CLASSES; ++c) {
                float s = feat[(cls_offset + c) * featH * featW + slot];
                if (s > best_conf) { best_conf = s; best_cls = c; }
            }
            if (best_conf < conf_thresh) continue;

            // ── DFL decode ───────────────────────────────────
            // DFL channels are interleaved: at each (H,W) position, the 4*REG_MAX
            // channels are [c0,c1,c2,c3, c0,c1,c2,c3, ...]
            float dist[4];
            const float* reg_base = feat + slot;   // [0] = c0 of first bin
            dfl_decode_interleaved(reg_base, featH, featW, REG_MAX, dist);

            // ── Anchor center (in padded-640 space) ───────────
            float ax = (static_cast<float>(gx) + 0.5f) * static_cast<float>(stride);
            float ay = (static_cast<float>(gy) + 0.5f) * static_cast<float>(stride);

            // ── Box corners ────────────────────────────────────
            float bx1 = ax - dist[0] * stride;
            float by1 = ay - dist[1] * stride;
            float bx2 = ax + dist[2] * stride;
            float by2 = ay + dist[3] * stride;

            // Clip to padded canvas
            bx1 = std::max(0.f,   std::min(bx1, static_cast<float>(INPUT_W)));
            by1 = std::max(0.f,   std::min(by1, static_cast<float>(INPUT_H)));
            bx2 = std::max(0.f,   std::min(bx2, static_cast<float>(INPUT_W)));
            by2 = std::max(0.f,   std::min(by2, static_cast<float>(INPUT_H)));

            // ── Remove letterbox padding → scaled original coords ──
            bx1 = (bx1 - static_cast<float>(padW)) / scale;
            by1 = (by1 - static_cast<float>(padH)) / scale;
            bx2 = (bx2 - static_cast<float>(padW)) / scale;
            by2 = (by2 - static_cast<float>(padH)) / scale;

            clip_box(bx1, by1, bx2, by2, origW, origH);

            out.push_back({bx1, by1, bx2, by2, best_conf, best_cls});
        }
    }
}

// ── 6. Per-class NMS ─────────────────────────────────────────
std::vector<BBox> nms_per_class(const std::vector<RawDet>& dets, float nms_thresh) {
    std::vector<BBox> result;

    for (int cls = 0; cls < NUM_CLASSES; ++cls) {
        std::vector<const RawDet*> cls_dets;
        for (const auto& d : dets) {
            if (d.cls == cls) cls_dets.push_back(&d);
        }

        std::sort(cls_dets.begin(), cls_dets.end(),
            [](const RawDet* a, const RawDet* b) { return a->conf > b->conf; });

        std::vector<char> sup(cls_dets.size(), 0);
        for (size_t i = 0; i < cls_dets.size(); ++i) {
            if (sup[i]) continue;
            const RawDet* keep = cls_dets[i];
            result.push_back({
                keep->x1, keep->y1, keep->x2, keep->y2,
                keep->conf, keep->cls,
                CLASS_NAMES[keep->cls]
            });

            for (size_t j = i + 1; j < cls_dets.size(); ++j) {
                if (sup[j]) continue;
                float iou = box_iou_xyxy(
                    keep->x1, keep->y1, keep->x2, keep->y2,
                    cls_dets[j]->x1, cls_dets[j]->y1,
                    cls_dets[j]->x2, cls_dets[j]->y2
                );
                if (iou > nms_thresh) sup[j] = 1;
            }
        }
    }
    return result;
}

}  // anonymous namespace

// ── Public API ─────────────────────────────────────────────────
std::vector<BBox> postprocess(
    const TRTEngine& engine,
    int          origW,
    int          origH,
    float        scale,
    int          padW,
    int          padH,
    float        conf_thresh,
    float        nms_thresh)
{
    // Discover which tensor is which by pixel count
    // Output tensors are at indices 1, 2, 3 (index 0 = input)
    struct FeatInfo {
        int idx;
        int H, W;
        int pixels;
    };
    std::vector<FeatInfo> feats;
    for (int i = 1; i < engine.numTensors(); ++i) {
        const auto& t = engine.tensor(i);
        if (t.nbDims < 3) continue;
        int H = t.dims[2];
        int W = t.dims[3];
        feats.push_back({i, H, W, H * W});
    }

    // Sort by pixel count: smallest=stride16, medium=stride8, largest=stride4
    std::sort(feats.begin(), feats.end(),
        [](const FeatInfo& a, const FeatInfo& b) { return a.pixels < b.pixels; });

    // Stride:  smallest→16,  medium→8,  largest→4
    int strides[3]   = {16, 8, 4};
    int feat_h[3], feat_w[3];
    const float* feat_data[3];

    for (int k = 0; k < (int)feats.size() && k < 3; ++k) {
        const auto& f = feats[k];
        feat_h[k]   = f.H;
        feat_w[k]   = f.W;
        feat_data[k]= static_cast<const float*>(engine.tensor(f.idx).hostBuf);
    }

    // Decode all scales
    std::vector<RawDet> all_dets;
    for (int k = 0; k < (int)feats.size(); ++k) {
        decode_feat(
            feat_data[k], feat_h[k], feat_w[k],
            strides[k],
            conf_thresh,
            all_dets,
            origW, origH, scale, padW, padH
        );
    }

    return nms_per_class(all_dets, nms_thresh);
}
