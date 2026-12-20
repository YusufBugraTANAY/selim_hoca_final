"""MoCo v2: query encoder, momentum (key) encoder and the queue (dynamic dictionary).

He et al., "Momentum Contrast for Unsupervised Visual Representation Learning", CVPR 2020
Chen et al., "Improved Baselines with Momentum Contrastive Learning", 2020 (MoCo v2)
"""
import copy
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class SplitBatchNorm(nn.BatchNorm2d):
    """BatchNorm that computes statistics separately on `num_splits` sub-batches.

    On a single GPU this simulates MoCo's *Shuffle BN*: together with shuffling the
    key batch, queries and their positive keys never share BN statistics, so the
    model cannot "cheat" the pretext task through BN information leakage.
    """

    def __init__(self, num_features, num_splits=8, **kw):
        super().__init__(num_features, **kw)
        self.num_splits = num_splits

    def forward(self, x):
        N, C, H, W = x.shape
        if self.training and self.num_splits > 1:
            s = self.num_splits
            assert N % s == 0, f"batch {N} not divisible by bn_splits {s}"
            rm = self.running_mean.repeat(s)
            rv = self.running_var.repeat(s)
            out = F.batch_norm(x.reshape(-1, C * s, H, W), rm, rv,
                               self.weight.repeat(s), self.bias.repeat(s),
                               True, self.momentum, self.eps).reshape(N, C, H, W)
            self.running_mean.data.copy_(rm.view(s, C).mean(0))
            self.running_var.data.copy_(rv.view(s, C).mean(0))
            return out
        return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias,
                            False, self.momentum, self.eps)


def resnet18_backbone(stem="stl", bn_splits=1):
    """ResNet-18 without the classifier -> 512-d features.

    stem="stl":      3x3 stride-1 conv + maxpool  -> 48x48 maps in layer1 (default, good for 96px)
    stem="imagenet": original 7x7 stride-2 conv + maxpool -> 24x24 (faster, a bit worse)
    """
    norm = partial(SplitBatchNorm, num_splits=bn_splits) if bn_splits > 1 else nn.BatchNorm2d
    net = torchvision.models.resnet18(weights=None, norm_layer=norm)
    if stem == "stl":
        net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    elif stem != "imagenet":
        raise ValueError(stem)
    net.fc = nn.Identity()
    return net


class Encoder(nn.Module):
    """backbone (512-d) + projection head (MLP in MoCo v2, linear in v1)."""

    def __init__(self, dim=128, mlp=True, stem="stl", bn_splits=1):
        super().__init__()
        self.backbone = resnet18_backbone(stem, bn_splits)
        self.head = (nn.Sequential(nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Linear(512, dim))
                     if mlp else nn.Linear(512, dim))

    def forward(self, x):
        return self.head(self.backbone(x))


class MoCo(nn.Module):
    def __init__(self, dim=128, K=4096, m=0.99, T=0.1, mlp=True, stem="stl", bn_splits=8):
        super().__init__()
        self.K, self.m, self.T = K, m, T
        self.encoder_q = Encoder(dim, mlp, stem, bn_splits)
        self.encoder_k = copy.deepcopy(self.encoder_q)
        for p in self.encoder_k.parameters():
            p.requires_grad = False
        # the queue: K negative keys, stored as columns
        self.register_buffer("queue", F.normalize(torch.randn(dim, K), dim=0))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @property
    def backbone(self):
        """The network we keep after pre-training (query encoder, no head)."""
        return self.encoder_q.backbone

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        for pq, pk in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            pk.data.mul_(self.m).add_(pq.data, alpha=1.0 - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        bs = keys.shape[0]
        ptr = int(self.queue_ptr)
        assert self.K % bs == 0, "K must be a multiple of the batch size"
        self.queue[:, ptr:ptr + bs] = keys.T.to(self.queue.dtype)
        self.queue_ptr[0] = (ptr + bs) % self.K

    def forward(self, im_q, im_k):
        """Returns (InfoNCE loss, instance-discrimination accuracy)."""
        q = F.normalize(self.encoder_q(im_q), dim=1)                       # [N,dim]
        with torch.no_grad():
            self._momentum_update_key_encoder()
            idx = torch.randperm(im_k.shape[0], device=im_k.device)        # shuffle BN
            k = F.normalize(self.encoder_k(im_k[idx]), dim=1)
            k = k[torch.argsort(idx)]                                      # un-shuffle
        l_pos = (q * k).sum(1, keepdim=True)                               # [N,1]
        l_neg = q @ self.queue.clone().detach().to(q.dtype)                # [N,K]
        logits = torch.cat([l_pos, l_neg], dim=1).float() / self.T
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        loss = F.cross_entropy(logits, labels)
        acc = (logits.argmax(1) == 0).float().mean()
        self._dequeue_and_enqueue(k)
        return loss, acc
