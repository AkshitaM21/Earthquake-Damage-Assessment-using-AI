"""Shared-weight pre/post encoder for building damage and ground disturbance."""
import torch
from torch import nn
from torch.nn import functional as F

from xbdmodel import DamageUNet


class SiameseUNet(DamageUNet):
    def __init__(self, base_channels=16, classes=4):
        super().__init__("post", base_channels)
        self.mode = "paired"
        self.input_channels = 6
        widths = [base_channels * 2**i for i in range(len(self.encoder))]
        self.temporal = nn.ModuleList(
            nn.Sequential(nn.Conv2d(2 * width, width, 1, bias=False),
                          nn.GroupNorm(4, width), nn.ReLU())
            for width in widths
        )
        self.damage = nn.Conv2d(base_channels, classes, 1)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 6 or min(image.shape[-2:]) < 16:
            raise ValueError("Expected Bx6xHxW paired RGB with H and W at least 16")
        pre, post = image.split(3, dim=1)
        skips = []
        for i, (block, projection) in enumerate(zip(self.encoder, self.temporal)):
            if i:
                pre, post = F.max_pool2d(pre, 2), F.max_pool2d(post, 2)
            pre, post = block(pre), block(post)
            skips.append(projection(torch.cat((post, (post - pre).abs()), dim=1)))
        x = skips[-1]
        for block, skip in zip(self.decoder, reversed(skips[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat((x, skip), dim=1))
        return {"localization_logits": self.localization(x), "damage_logits": self.damage(x)}
