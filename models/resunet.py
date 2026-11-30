import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepDeltaBlock(nn.Module):
    """
    Experimental Deep Delta block adapted for 2D CNN feature maps.

    Feature-map version of a gated directional update:
        X_new = X + beta * k * (v - <k, X>)

    k is normalized across channels at each spatial location.
    v and beta are scalar maps at each spatial location.
    beta is constrained to (0, 2).
    """ 

    def __init__(self, channels: int):
        super().__init__()
        self.pre = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.k_branch = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.v_branch = nn.Conv2d(channels, 1, kernel_size=1)
        self.beta_branch = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        self.post = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        z = self.pre(x)

        # Direction vector, normalized over feature channels at each pixel.
        k = self.k_branch(z)
        k = F.normalize(k, p=2, dim=1, eps=1e-6)

        # Scalar target/value and gated update strength at each pixel.
        v = self.v_branch(z)
        beta = 2.0 * self.beta_branch(z)

        # Channel-wise projection of the input feature onto direction k.
        projection = torch.sum(k * z, dim=1, keepdim=True)

        # Deep Delta update.
        delta = beta * k * (v - projection)
        updated = z + delta

        return self.activation(identity + self.post(updated))


class ConvDown(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.delta = DeepDeltaBlock(out_channels)

    def forward(self, x):
        return self.delta(self.down(x))


class ConvUp(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.delta = DeepDeltaBlock(out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.fuse(x)
        return self.delta(x)


class ResUNet(nn.Module):
    """
    Deep Delta Learning-based U-Net adaptation for binary MRI tumor segmentation.

    Kept under the name ResUNet for compatibility with existing project imports:
        from models.resunet import ResUNet

    Input:  [B, 1, H, W]
    Output: [B, 1, H, W] logits (use sigmoid for probabilities)
    """

    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stem_delta = DeepDeltaBlock(32)

        self.enc1 = ConvDown(32, 64)
        self.enc2 = ConvDown(64, 128)
        self.enc3 = ConvDown(128, 256)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            DeepDeltaBlock(256),
        )

        self.dec3 = ConvUp(256, 256, 256)
        self.dec2 = ConvUp(256, 128, 128)
        self.dec1 = ConvUp(128, 64, 64)
        self.dec0 = ConvUp(64, 32, 32)

        self.output = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        s0 = self.stem_delta(self.stem(x))  # full resolution
        s1 = self.enc1(s0)                 # 1/2
        s2 = self.enc2(s1)                 # 1/4
        s3 = self.enc3(s2)                 # 1/8
        b = self.bottleneck(s3)

        x = self.dec3(b, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)
        x = self.dec0(x, s0)

        return self.output(x)
