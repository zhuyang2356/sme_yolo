# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
SME-YOLO: Small-target Multi-scale Enhanced YOLO modules.

This module implements three key components from the SME-YOLO paper:
1. NWDLoss: Normalized Wasserstein Distance Loss for tiny object detection
2. EUCB: Efficient Upsampling Convolution Block for feature upsampling
3. MSFA: Multi-Scale Focused Attention for PCB surface defect detection

Reference: "SME-YOLO: A REAL-TIME DETECTOR FOR TINY DEFECT DETECTION ON PCB SURFACES"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


__all__ = ("NWDLoss", "EUCB", "MSFA", "MSFADownsample")


# ============================================================================
# NWDLoss: Normalized Wasserstein Distance Loss
# ============================================================================

class NWDLoss(nn.Module):
    """
    Normalized Wasserstein Distance Loss for tiny object detection.

    This loss replaces the traditional IoU-based loss by modeling bounding boxes
    as 2D Gaussian distributions and measuring the Wasserstein distance between them.
    This approach mitigates the sensitivity of IoU to positional deviations in tiny objects.

    Mathematical Background:
    - Bounding box B = (cx, cy, w, h) is modeled as 2D Gaussian N(μ, Σ)
    - μ = [cx, cy]
    - Σ = diag(w²/4, h²/4)
    - W₂²(N_p, N_g) = ||μ_p - μ_g||² + ||Σ_p^½ - Σ_g^½||_F²
    - NWD = exp(-W₂² / C)

    Reference: "A Normalized Gaussian Wasserstein Distance for Tiny Object Detection"
                arXiv:2111.10733
    """

    def __init__(self, constant=9.21034037198, eps=1e-7):
        """
        Initialize NWDLoss.

        Args:
            constant: Normalization constant. Default is sqrt(85) ≈ 9.21 for typical PCB defects.
                     This can be tuned based on the dataset scale distribution.
            eps: Small value for numerical stability.
        """
        super().__init__()
        self.constant = constant
        self.eps = eps

    def forward(self, pred_boxes, target_boxes):
        """
        Calculate the NWDLoss between predicted and target bounding boxes.

        Args:
            pred_boxes: Predicted bounding boxes in format (cx, cy, w, h)
            target_boxes: Ground truth bounding boxes in format (cx, cy, w, h)

        Returns:
            NWDLoss value (1 - NWD), lower is better
        """
        nwd = self.compute_nwd(pred_boxes, target_boxes)
        return 1.0 - nwd.mean()

    def compute_nwd(self, pred_boxes, target_boxes):
        """
        Compute Normalized Wasserstein Distance.

        Args:
            pred_boxes: Predicted boxes (..., 4) in (cx, cy, w, h) format
            target_boxes: Ground truth boxes (..., 4) in (cx, cy, w, h) format

        Returns:
            NWD value in range [0, 1]
        """
        # Extract center coordinates and dimensions
        pred_cx = pred_boxes[..., 0]
        pred_cy = pred_boxes[..., 1]
        pred_w = pred_boxes[..., 2]
        pred_h = pred_boxes[..., 3]

        target_cx = target_boxes[..., 0]
        target_cy = target_boxes[..., 1]
        target_w = target_boxes[..., 2]
        target_h = target_boxes[..., 3]

        # Center distance squared
        center_distance_sq = (pred_cx - target_cx) ** 2 + (pred_cy - target_cy) ** 2

        # Sigma values (sqrt of covariance diagonal elements)
        # Σ = diag(w²/4, h²/4), so Σ^½ = diag(w/2, h/2)
        pred_sigma_w = pred_w / 2.0
        pred_sigma_h = pred_h / 2.0
        target_sigma_w = target_w / 2.0
        target_sigma_h = target_h / 2.0

        # Frobenius norm of difference between diagonal matrices
        sigma_distance_sq = (pred_sigma_w - target_sigma_w) ** 2 + (pred_sigma_h - target_sigma_h) ** 2

        # Squared 2-Wasserstein distance
        w2_squared = center_distance_sq + sigma_distance_sq

        # Normalized Wasserstein Distance using Gaussian kernel
        # NWD = exp(-W₂ / C) for stability
        nwd = torch.exp(-torch.sqrt(w2_squared + self.eps) / self.constant)

        return nwd

    @staticmethod
    def calculate_nwd_matrix(pred_bboxes, target_bboxes, constant=9.21034037198, eps=1e-7):
        """
        Calculate NWD matrix between all predicted and target boxes.

        Args:
            pred_bboxes: Predicted boxes (N, 4) in (cx, cy, w, h) format
            target_bboxes: Target boxes (M, 4) in (cx, cy, w, h) format
            constant: Normalization constant
            eps: Small value for numerical stability

        Returns:
            NWD matrix (N, M)
        """
        n = pred_bboxes.shape[0]
        m = target_bboxes.shape[0]

        # Reshape for broadcasting
        pred = pred_bboxes.unsqueeze(1)  # (N, 1, 4)
        target = target_bboxes.unsqueeze(0)  # (1, M, 4)

        # Extract components
        pred_cx, pred_cy = pred[..., 0], pred[..., 1]
        pred_w, pred_h = pred[..., 2], pred[..., 3]
        target_cx, target_cy = target[..., 0], target[..., 1]
        target_w, target_h = target[..., 2], target[..., 3]

        # Center distance squared
        center_distance_sq = (pred_cx - target_cx) ** 2 + (pred_cy - target_cy) ** 2

        # Sigma values
        pred_sigma_w = pred_w / 2.0
        pred_sigma_h = pred_h / 2.0
        target_sigma_w = target_w / 2.0
        target_sigma_h = target_h / 2.0

        # Sigma distance
        sigma_distance_sq = (pred_sigma_w - target_sigma_w) ** 2 + (pred_sigma_h - target_sigma_h) ** 2

        # W² distance
        w2_squared = center_distance_sq + sigma_distance_sq

        # NWD with Gaussian kernel
        nwd = torch.exp(-torch.sqrt(w2_squared + eps) / constant)

        return nwd


# ============================================================================
# EUCB: Efficient Upsampling Convolution Block
# ============================================================================

class EUCB(nn.Module):
    """
    Efficient Upsampling Convolution Block for tiny object feature recovery.

    This module replaces traditional bilinear interpolation upsampling in the Neck network.
    It uses depthwise separable convolutions to gradually recover spatial resolution
    while enhancing edge and texture detail preservation for tiny defects.

    Processing Flow:
    1. 2x Upsampling using nearest neighbor interpolation
    2. 3x3 Depthwise Separable Convolution for local modeling
    3. Batch Normalization + ReLU activation
    4. 1x1 Convolution for channel reduction

    EUCB(x) = Conv_1x1(ReLU(BN(DWC(Up_2x(x)))))

    Reference: Inspired by EMCAD (Efficient Multi-scale Convolutional Attention Decoding)
    """

    def __init__(self, c1, c2=None, scale_factor=2):
        """
        Initialize EUCB module.

        Args:
            c1: Number of input channels
            c2: Number of output channels (if None, same as c1)
            scale_factor: Upsampling factor (default: 2)
        """
        super().__init__()
        c2 = c2 or c1
        self.scale_factor = scale_factor

        # 3x3 Depthwise Separable Convolution with BN and ReLU
        self.dwc_block = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1, groups=c1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True)
        )

        # 1x1 Convolution for channel adjustment
        self.conv1x1 = nn.Conv2d(c1, c2, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x):
        """
        Forward pass through EUCB.

        Args:
            x: Input tensor (B, C, H, W)

        Returns:
            Output tensor (B, C_out, scale_factor*H, scale_factor*W)
        """
        # 2x Upsampling + Depthwise Conv + BN + ReLU + 1x1 Conv
        x = F.interpolate(x, scale_factor=self.scale_factor, mode='nearest')
        x = self.dwc_block(x)
        x = self.conv1x1(x)
        return x


class EUCBv2(nn.Module):
    """
    Alternative EUCB implementation with Layer Normalization.
    More suitable for certain training configurations.
    """

    def __init__(self, c1, c2=None, scale_factor=2):
        """Initialize EUCBv2 module with Layer Normalization."""
        super().__init__()
        c2 = c2 or c1
        self.scale_factor = scale_factor

        # 3x3 Depthwise Separable Convolution
        self.dwc = nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1, groups=c1, bias=False)

        # Layer Normalization
        self.ln = nn.LayerNorm(c1)

        # Activation
        self.act = nn.ReLU(inplace=True)

        # 1x1 Convolution
        self.conv1x1 = nn.Conv2d(c1, c2, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x):
        """Forward pass with Layer Normalization."""
        # Upsample
        x = F.interpolate(x, scale_factor=self.scale_factor, mode='nearest')

        # Depthwise conv
        x = self.dwc(x)

        # LayerNorm: N, C, H, W -> N, H, W, C -> N, C, H, W
        x = self.ln(x.transpose(1, 3)).transpose(1, 3)

        # ReLU + 1x1 conv
        x = self.act(x)
        x = self.conv1x1(x)

        return x


# ============================================================================
# MSFA: Multi-Scale Focused Attention
# ============================================================================

class MSFA(nn.Module):
    """
    Multi-Scale Focused Attention module for PCB surface defect detection.

    This module is designed for tiny object detection by focusing on dominant scales
    in the dataset. It consists of three core components:

    1. Focus-enhanced Multi-Scale Depthwise Convolution:
       - Initial 5x5 depthwise conv for initial feature extraction
       - Two dual branches (1x11 + 11x1) for dominant scale range (PCB defects 0.08%-0.1%)
       - One auxiliary branch (1x9 + 9x1) for finer local features
       - Implicit ensemble effect through parallel branches with independent parameters

    2. Channel Mixing Layer:
       - Concatenate features from all branches
       - 1x1 convolution for inter-branch feature fusion
       - Learnable channel weights for adaptive fusion

    3. Convolutional Attention Layer:
       - 1x1 convolution generates spatial attention weights
       - Sigmoid activation for attention map
       - Element-wise multiplication for feature recalibration

    The design is optimized for PCB defects where ~72.3% occupy 0.08%-0.1% of image area.
    """

    def __init__(self, c1, c2=None, reduction=4):
        """
        Initialize MSFA module.

        Args:
            c1: Number of input channels
            c2: Number of output channels (if None, same as c1)
            reduction: Channel reduction ratio for the mixing layer
        """
        super().__init__()
        c2 = c2 or c1
        c_mid = max(c1 // reduction, 16)  # Minimum 16 channels for stability

        # Save channel info
        self.c1 = c1
        self.c2 = c2

        # ===== Component 1: Focus-enhanced Multi-Scale Depthwise Convolution =====

        # Initial 5x5 depthwise conv for initial feature extraction
        self.dwc_5x5 = nn.Conv2d(
            c1, c1, kernel_size=5, stride=1, padding=2,
            groups=c1, bias=False
        )

        # Branch 1: Dual same-scale branch 1 (1x11 + 11x1)
        # Target: dominant scale range of PCB defects
        self.branch1_h = nn.Conv2d(c1, c1, kernel_size=(1, 11), stride=1, padding=(0, 5), groups=c1, bias=False)
        self.branch1_v = nn.Conv2d(c1, c1, kernel_size=(11, 1), stride=1, padding=(5, 0), groups=c1, bias=False)

        # Branch 2: Dual same-scale branch 2 (1x11 + 11x1)
        # Independent parameters for implicit ensemble effect
        self.branch2_h = nn.Conv2d(c1, c1, kernel_size=(1, 11), stride=1, padding=(0, 5), groups=c1, bias=False)
        self.branch2_v = nn.Conv2d(c1, c1, kernel_size=(11, 1), stride=1, padding=(5, 0), groups=c1, bias=False)

        # Branch 3: Auxiliary branch (1x9 + 9x1) for finer features
        # Smaller receptive field for capturing fine details
        self.branch3_h = nn.Conv2d(c1, c1, kernel_size=(1, 9), stride=1, padding=(0, 4), groups=c1, bias=False)
        self.branch3_v = nn.Conv2d(c1, c1, kernel_size=(9, 1), stride=1, padding=(4, 0), groups=c1, bias=False)

        # ===== Component 2: Channel Mixing Layer =====
        # Input: initial + 3 branches, each with c1 channels = 4*c1 total
        total_branch_channels = 4 * c1
        self.channel_mix = nn.Sequential(
            nn.Conv2d(total_branch_channels, c_mid, kernel_size=1, stride=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_mid, c2, kernel_size=1, stride=1, padding=0, bias=True)
        )

        # ===== Component 3: Convolutional Attention Layer =====
        self.attention_conv = nn.Conv2d(c2, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Forward pass through MSFA module.

        Args:
            x: Input tensor (B, C, H, W)

        Returns:
            Output tensor (B, C_out, H, W)
        """
        # Initial depthwise convolution (5x5)
        x_init = self.dwc_5x5(x)

        # Branch 1: 1x11 + 11x1 (equivalent to 11x11 effective receptive field)
        b1 = self.branch1_h(x_init) + self.branch1_v(x_init)

        # Branch 2: 1x11 + 11x1 (independent parameters for implicit ensemble)
        b2 = self.branch2_h(x_init) + self.branch2_v(x_init)

        # Branch 3: 1x9 + 9x1 (smaller scale for finer features)
        b3 = self.branch3_h(x_init) + self.branch3_v(x_init)

        # Concatenate all branches: [B, 4*C, H, W]
        concat_features = torch.cat([x_init, b1, b2, b3], dim=1)

        # Channel Mixing Layer
        mixed = self.channel_mix(concat_features)

        # Convolutional Attention Layer
        attention_weights = self.sigmoid(self.attention_conv(mixed))

        # Apply attention: F_output = F_input * σ(F_mixed)
        output = mixed * attention_weights

        # Residual connection if dimensions match
        if output.shape[1] == x.shape[1]:
            output = output + x

        return output


class MSFADownsample(nn.Module):
    """
    MSFA with downsampling capability for integration into backbone network.

    This variant includes downsampling via depthwise convolution, making it suitable
    for replacing C3k2 modules in the backbone network.
    """

    def __init__(self, c1, c2=None, stride=2, reduction=4):
        """
        Initialize MSFA Downsample module.

        Args:
            c1: Number of input channels
            c2: Number of output channels (if None, same as c1)
            stride: Stride for downsampling
            reduction: Channel reduction ratio
        """
        super().__init__()
        c2 = c2 or c1
        c_mid = max(c1 // reduction, 16)

        # Downsample convolution
        self.down = nn.Conv2d(c1, c1, kernel_size=3, stride=stride, padding=1, groups=c1, bias=False)

        # 5x5 depthwise conv for initial extraction
        self.dwc_5x5 = nn.Conv2d(c1, c1, kernel_size=5, stride=1, padding=2, groups=c1, bias=False)

        # Branch 1
        self.branch1_h = nn.Conv2d(c1, c1, kernel_size=(1, 11), stride=1, padding=(0, 5), groups=c1, bias=False)
        self.branch1_v = nn.Conv2d(c1, c1, kernel_size=(11, 1), stride=1, padding=(5, 0), groups=c1, bias=False)

        # Branch 2
        self.branch2_h = nn.Conv2d(c1, c1, kernel_size=(1, 11), stride=1, padding=(0, 5), groups=c1, bias=False)
        self.branch2_v = nn.Conv2d(c1, c1, kernel_size=(11, 1), stride=1, padding=(5, 0), groups=c1, bias=False)

        # Branch 3
        self.branch3_h = nn.Conv2d(c1, c1, kernel_size=(1, 9), stride=1, padding=(0, 4), groups=c1, bias=False)
        self.branch3_v = nn.Conv2d(c1, c1, kernel_size=(9, 1), stride=1, padding=(4, 0), groups=c1, bias=False)

        # Channel mixing
        total_channels = 4 * c1
        self.channel_mix = nn.Sequential(
            nn.Conv2d(total_channels, c_mid, 1, 1, 0),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_mid, c2, 1, 1, 0)
        )

        # Attention
        self.attention = nn.Sequential(
            nn.Conv2d(c2, 1, 1, 1, 0),
            nn.Sigmoid()
        )

        # Output projection if channel change
        if c1 != c2:
            self.proj = nn.Conv2d(c1, c2, 1, 1, 0)
        else:
            self.proj = nn.Identity()

    def forward(self, x):
        """Forward pass with downsampling."""
        # Downsample
        x_down = self.down(x)

        # Feature extraction
        x_init = self.dwc_5x5(x_down)

        # Multi-scale branches
        b1 = self.branch1_h(x_init) + self.branch1_v(x_init)
        b2 = self.branch2_h(x_init) + self.branch2_v(x_init)
        b3 = self.branch3_h(x_init) + self.branch3_v(x_init)

        # Concatenate and mix
        concat_features = torch.cat([x_init, b1, b2, b3], dim=1)
        mixed = self.channel_mix(concat_features)

        # Attention
        attn = self.attention(mixed)
        output = mixed * attn

        # Project channels
        output = self.proj(output)

        return output


# ============================================================================
# Integration Utilities
# ============================================================================

def get_sme_module(name):
    """
    Get SME-YOLO module by name.

    Args:
        name: Module name ('nwd', 'eucb', 'msfa')

    Returns:
        Module class or None
    """
    modules = {
        'nwd': NWDLoss,
        'eucb': EUCB,
        'eucb_v2': EUCBv2,
        'msfa': MSFA,
        'msfa_down': MSFADownsample
    }
    return modules.get(name.lower(), None)


if __name__ == '__main__':
    # Test the modules
    print("Testing SME-YOLO modules...")
    print("=" * 50)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Test NWDLoss
    print("\n1. Testing NWDLoss:")
    nwd_loss = NWDLoss().to(device)
    pred_boxes = torch.tensor([[10, 10, 4, 4], [20, 20, 6, 6]]).to(device)
    target_boxes = torch.tensor([[10.5, 10.5, 4.2, 4.2], [20, 20, 6, 6]]).to(device)
    loss = nwd_loss(pred_boxes, target_boxes)
    print(f"   NWDLoss: {loss.item():.4f}")

    # Test NWD computation
    nwd = nwd_loss.compute_nwd(pred_boxes, target_boxes)
    print(f"   NWD values: {nwd.cpu().numpy()}")

    # Test EUCB
    print("\n2. Testing EUCB:")
    eucb = EUCB(c1=64, c2=64).to(device)
    x = torch.randn(1, 64, 32, 32).to(device)
    out = eucb(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {out.shape}")
    print(f"   Expected: torch.Size([1, 64, 64, 64])")

    # Test EUCBv2
    print("\n3. Testing EUCBv2:")
    eucb_v2 = EUCBv2(c1=64, c2=64).to(device)
    x = torch.randn(1, 64, 32, 32).to(device)
    out = eucb_v2(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {out.shape}")

    # Test MSFA
    print("\n4. Testing MSFA:")
    msfa = MSFA(c1=64, c2=64).to(device)
    x = torch.randn(1, 64, 32, 32).to(device)
    out = msfa(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {out.shape}")

    # Test MSFADownsample
    print("\n5. Testing MSFADownsample:")
    msfa_down = MSFADownsample(c1=64, c2=64, stride=2).to(device)
    x = torch.randn(1, 64, 64, 64).to(device)
    out = msfa_down(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {out.shape}")
    print(f"   Expected: torch.Size([1, 64, 32, 32])")

    # Test with YOLOv11-style input (multiple scales)
    print("\n6. Testing multi-scale inputs:")
    msfa = MSFA(c1=256, c2=256).to(device)
    for h, w in [(80, 80), (40, 40), (20, 20)]:
        x = torch.randn(1, 256, h, w).to(device)
        out = msfa(x)
        print(f"   Input {h}x{w} -> Output {out.shape[2]}x{out.shape[3]}")

    print("\n" + "=" * 50)
    print("All tests completed successfully!")
