# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
SME-YOLO Model - Simple Exportable Version
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sme_modules import NWDLoss, EUCB, MSFA


def autopad(k, p=None, d=1):
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class SPPF(nn.Module):
    def __init__(self, c1, c2, k=5):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(3))
        return self.cv2(torch.cat(y, 1))


class DFL(nn.Module):
    def __init__(self, c1=16):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        b, _, a = x.shape
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)


class Detect(nn.Module):
    dynamic = False
    export = False
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)

    def __init__(self, nc=80, ch=()):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 16
        self.no = nc + self.reg_max * 4
        self.stride = torch.zeros(self.nl)

        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100))
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for x in ch
        )
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def forward(self, x):
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)
        return x

    def bias_init(self):
        m = self
        for a, b, s in zip(m.cv2, m.cv3, m.stride):
            a[-1].bias.data[:] = 1.0
            b[-1].bias.data[:self.nc] = torch.log(torch.tensor(5 / self.nc / (640 / s) ** 2, device=b[-1].bias.device))


class SMEYOLO(nn.Module):
    """
    SME-YOLO: Simple model for ONNX export.
    
    Architecture:
    - Backbone with MSFA module
    - Neck with EUCB upsampling
    - Standard detection head
    """

    def __init__(self, nc=80, use_nwd=True):
        super().__init__()
        self.nc = nc
        self.use_nwd = use_nwd

        if use_nwd:
            self.nwd_loss = NWDLoss()

        # Fixed channels: 128, 256, 512
        c3, c4, c5 = 128, 256, 512

        # Backbone
        self.conv0 = Conv(3, c3, 3, 2)    # 640->320
        self.conv1 = Conv(c3, c3, 3, 2)      # 320->160
        self.c2f_1 = C2f(c3, c3, n=1)      # 160, 128
        self.conv2 = Conv(c3, c4, 3, 2)      # 160->80, 128->256
        self.c2f_2 = C2f(c4, c4, n=1)      # 80, 256
        self.conv3 = Conv(c4, c4, 3, 2)      # 80->40
        self.c2f_3 = C2f(c4, c4, n=1)       # 40, 256
        self.conv4 = Conv(c4, c5, 3, 2)      # 40->20, 256->512
        self.msfa = MSFA(c5, c5)             # 20, 512 with MSFA

        # Neck
        self.sppf = SPPF(c5, c5)            # 20, 512
        
        # Upsample path with EUCB
        self.eucb1 = EUCB(c5, c4)           # upsample 2x, 512->256
        self.conv_up1 = Conv(c4 + c4, c4, 1)  # concat: 256+256=512 -> 256
        
        self.eucb2 = EUCB(c4, c4)           # upsample 2x, 256->256 (keep same for P4/16)
        self.conv_up2 = Conv(c4 + c4, c4, 1)  # concat: 256+256=512 -> 256

        # Detection head
        self.detect = Detect(nc, ch=(c3, c4, c5))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.detect.stride = torch.tensor([8, 16, 32])
        self.detect.bias_init()

    def forward(self, x):
        # Backbone
        x1 = self.conv0(x)       # 1/2, 320
        x1 = self.conv1(x1)     # 1/4, 160
        x1 = self.c2f_1(x1)    # P3/8, 128
        x2 = self.conv2(x1)     # 1/8, 80
        x2 = self.c2f_2(x2)    # P4/16, 256
        x3 = self.conv3(x2)     # 1/16, 40
        x3 = self.c2f_3(x3)     # 40, 256
        x4 = self.conv4(x3)     # 1/32, 20
        x4 = self.msfa(x4)      # P5/32, 512 with MSFA

        # Neck with EUCB
        x = self.sppf(x4)       # 20, 512
        x = self.eucb1(x)       # upsample 2x -> 40, 256
        x = torch.cat([x, x3], dim=1)  # 256 + 256 = 512
        x = self.conv_up1(x)     # 512 -> 256
        
        x = self.eucb2(x)       # upsample 2x -> 80, 256
        x = torch.cat([x, x2], dim=1)  # 256 + 256 = 512
        x = self.conv_up2(x)     # 512 -> 256

        # Detection: P3/8, P4/16, P5/32
        return self.detect([x1, x, x4])

    def compute_loss(self, pred_boxes, target_boxes):
        if self.use_nwd and hasattr(self, 'nwd_loss'):
            return self.nwd_loss(pred_boxes, target_boxes)
        return torch.tensor(0.0, device=pred_boxes.device)


def build_sme_yolo(nc=80, pretrained=False):
    return SMEYOLO(nc=nc)


def export_to_onnx(model, output_path, input_shape=(1, 3, 640, 640)):
    model.eval()
    dummy_input = torch.randn(input_shape)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=['images'],
        output_names=['output0', 'output1', 'output2'],
        dynamic_axes={'images': {0: 'batch_size'}},
        verbose=False
    )
    print(f"Model exported to ONNX: {output_path}")


def export_to_torchscript(model, output_path, input_shape=(1, 3, 640, 640)):
    model.eval()
    dummy_input = torch.randn(input_shape)
    traced = torch.jit.trace(model, dummy_input)
    traced.save(output_path)
    print(f"Model exported to TorchScript: {output_path}")


if __name__ == '__main__':
    print("Testing SME-YOLO model...")
    print("=" * 50)

    model = build_sme_yolo(nc=80)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    x = torch.randn(1, 3, 640, 640)
    out = model(x)
    print(f"Input: {x.shape}")
    print(f"Output: {[o.shape for o in out]}")

    loss = model.compute_loss(
        torch.tensor([[100, 100, 50, 50]]).float(),
        torch.tensor([[105, 105, 48, 48]]).float()
    )
    print(f"NWDLoss: {loss.item():.4f}")

    print("\nTest passed!")
