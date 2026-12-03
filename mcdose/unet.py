"""A small 3D U-Net for dose prediction (PyTorch).

Encoder: 32^3 -> 16^3 -> 8^3 -> 4^3 (more channels, less resolution: learns
'where is the beam, what did it pass through'). Decoder upsamples back to 32^3,
and skip connections hand over fine detail from the matching encoder level.

Dropout layers stay switched ON at prediction time for 'MC dropout': run the
network many times, and the spread of the answers estimates its uncertainty.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(c_in, c_out, p_drop):
    return nn.Sequential(
        nn.Conv3d(c_in, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.ReLU(inplace=True),
        nn.Dropout3d(p_drop),
        nn.Conv3d(c_out, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.ReLU(inplace=True),
    )


class Up(nn.Module):
    """Upsample x2 (nearest neighbour) then a 1x1x1 conv to change channels.
    (Avoids ConvTranspose3d, which some backends such as Apple MPS lack.)"""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = nn.Conv3d(c_in, c_out, 1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet3D(nn.Module):
    def __init__(self, in_ch=3, base=16, p_drop=0.1):
        super().__init__()
        b = base
        self.enc1 = conv_block(in_ch, b, p_drop)
        self.enc2 = conv_block(b, 2 * b, p_drop)
        self.enc3 = conv_block(2 * b, 4 * b, p_drop)
        self.bottom = conv_block(4 * b, 8 * b, p_drop)
        self.pool = nn.MaxPool3d(2)
        self.up3, self.dec3 = Up(8 * b, 4 * b), conv_block(8 * b, 4 * b, p_drop)
        self.up2, self.dec2 = Up(4 * b, 2 * b), conv_block(4 * b, 2 * b, p_drop)
        self.up1, self.dec1 = Up(2 * b, b), conv_block(2 * b, b, p_drop)
        self.head = nn.Conv3d(b, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)                       # 32^3
        e2 = self.enc2(self.pool(e1))           # 16^3
        e3 = self.enc3(self.pool(e2))           # 8^3
        z = self.bottom(self.pool(e3))          # 4^3
        d3 = self.dec3(torch.cat([self.up3(z), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return F.softplus(self.head(d1))[:, 0]  # dose >= 0, shape (B, 32, 32, 32)


def enable_mc_dropout(model):
    """Eval mode everywhere except dropout layers."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout3d):
            m.train()
