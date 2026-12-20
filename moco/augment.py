"""MoCo v2 augmentations, implemented in pure PyTorch so they run on the GPU
on whole batches, with independent random parameters for every image.

Pipeline (as in MoCo v2 / SimCLR):
    RandomResizedCrop(96, scale=(0.2, 1)) + HorizontalFlip
    ColorJitter(0.4, 0.4, 0.4, 0.1) with p=0.8
    RandomGrayscale p=0.2
    GaussianBlur(sigma in [0.1, 2.0]) with p=0.5
    Normalize(STL-10 mean/std)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import STL10_MEAN, STL10_STD

_GRAY_W = (0.299, 0.587, 0.114)

# RGB <-> YIQ (used for hue rotation)
_RGB2YIQ = torch.tensor([[0.299, 0.587, 0.114],
                         [0.596, -0.274, -0.322],
                         [0.211, -0.523, 0.312]])
_YIQ2RGB = torch.linalg.inv(_RGB2YIQ)


def _gray(x):
    w = x.new_tensor(_GRAY_W).view(1, 3, 1, 1)
    return (x * w).sum(1, keepdim=True)


def _u(n, lo, hi, device):
    return torch.empty(n, device=device).uniform_(lo, hi)


def normalize(x, mean=STL10_MEAN, std=STL10_STD):
    """x: float tensor in [0,1], [B,3,H,W]."""
    m = x.new_tensor(mean).view(1, 3, 1, 1)
    s = x.new_tensor(std).view(1, 3, 1, 1)
    return (x - m) / s


class MoCoV2Augment(nn.Module):
    def __init__(self, size=96, scale=(0.2, 1.0), ratio=(3 / 4, 4 / 3),
                 jitter=(0.4, 0.4, 0.4, 0.1), p_jitter=0.8, p_gray=0.2,
                 p_blur=0.5, blur_sigma=(0.1, 2.0), blur_kernel=9, p_flip=0.5,
                 do_normalize=True):
        super().__init__()
        self.size, self.scale, self.ratio = size, scale, ratio
        self.jitter, self.p_jitter, self.p_gray = jitter, p_jitter, p_gray
        self.p_blur, self.blur_sigma, self.blur_kernel = p_blur, blur_sigma, blur_kernel
        self.p_flip, self.do_normalize = p_flip, do_normalize

    # ---------------------------------------------------------------- geometry
    def resized_crop_flip(self, x):
        B, dev = x.shape[0], x.device
        area = _u(B, *self.scale, dev)
        logr = _u(B, math.log(self.ratio[0]), math.log(self.ratio[1]), dev)
        r = logr.exp()
        w = (area * r).sqrt().clamp(max=1.0)  # crop width as a fraction of the image
        h = (area / r).sqrt().clamp(max=1.0)
        cx = (torch.rand(B, device=dev) * 2 - 1) * (1 - w)
        cy = (torch.rand(B, device=dev) * 2 - 1) * (1 - h)
        flip = torch.where(torch.rand(B, device=dev) < self.p_flip, -1.0, 1.0)
        theta = torch.zeros(B, 2, 3, device=dev, dtype=x.dtype)
        theta[:, 0, 0] = w * flip
        theta[:, 0, 2] = cx
        theta[:, 1, 1] = h
        theta[:, 1, 2] = cy
        grid = F.affine_grid(theta, (B, 3, self.size, self.size), align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection",
                             align_corners=False)

    # ------------------------------------------------------------------ colour
    def color_jitter(self, x):
        B, dev = x.shape[0], x.device
        b, c, s, h = self.jitter
        v = lambda t: t.view(B, 1, 1, 1)
        y = x * v(_u(B, 1 - b, 1 + b, dev))                                   # brightness
        y = y.clamp(0, 1)
        m = _gray(y).mean((1, 2, 3), keepdim=True)
        y = ((y - m) * v(_u(B, 1 - c, 1 + c, dev)) + m).clamp(0, 1)          # contrast
        g = _gray(y)
        y = ((y - g) * v(_u(B, 1 - s, 1 + s, dev)) + g).clamp(0, 1)          # saturation
        ang = _u(B, -h, h, dev) * 2 * math.pi                                 # hue (YIQ rotation)
        cos, sin = ang.cos(), ang.sin()
        rot = torch.zeros(B, 3, 3, device=dev)
        rot[:, 0, 0] = 1
        rot[:, 1, 1], rot[:, 1, 2] = cos, -sin
        rot[:, 2, 1], rot[:, 2, 2] = sin, cos
        M = _YIQ2RGB.to(dev) @ rot @ _RGB2YIQ.to(dev)                         # [B,3,3]
        y = torch.einsum("bij,bjhw->bihw", M.to(y.dtype), y).clamp(0, 1)
        apply = v(torch.rand(B, device=dev) < self.p_jitter)
        return torch.where(apply, y, x)

    def grayscale(self, x):
        B = x.shape[0]
        apply = (torch.rand(B, device=x.device) < self.p_gray).view(B, 1, 1, 1)
        return torch.where(apply, _gray(x).expand_as(x), x)

    def gaussian_blur(self, x):
        B, C, H, W = x.shape
        dev, k = x.device, self.blur_kernel
        sigma = _u(B, *self.blur_sigma, dev).view(B, 1)
        r = torch.arange(k, device=dev, dtype=x.dtype) - (k - 1) / 2
        ker = torch.exp(-(r.view(1, k) ** 2) / (2 * sigma ** 2))
        ker = (ker / ker.sum(1, keepdim=True)).to(x.dtype)                   # [B,k]
        ker = ker.repeat_interleave(C, 0)                                     # [B*C,k]
        y = x.reshape(1, B * C, H, W)
        p = (k - 1) // 2
        y = F.conv2d(F.pad(y, (p, p, 0, 0), mode="reflect"), ker.view(B * C, 1, 1, k), groups=B * C)
        y = F.conv2d(F.pad(y, (0, 0, p, p), mode="reflect"), ker.view(B * C, 1, k, 1), groups=B * C)
        y = y.view(B, C, H, W)
        apply = (torch.rand(B, device=dev) < self.p_blur).view(B, 1, 1, 1)
        return torch.where(apply, y, x)

    # ----------------------------------------------------------------- forward
    @torch.no_grad()
    def forward(self, x):
        """x: float [B,3,H,W] in [0,1] (any device). Returns augmented batch."""
        x = self.resized_crop_flip(x)
        x = self.color_jitter(x)
        x = self.grayscale(x)
        x = self.gaussian_blur(x)
        return normalize(x) if self.do_normalize else x
