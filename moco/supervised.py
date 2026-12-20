"""Supervised training on the 5k labelled STL-10 images.

Used for two baselines:
  * from scratch  (init_state=None): what you get with labels only, no MoCo
  * fine-tune     (init_state=MoCo backbone): MoCo pre-training + labels
"""
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .augment import MoCoV2Augment
from .evaluate import extract_features  # noqa: F401  (re-exported for notebooks)
from .augment import normalize
from .linear import load_backbone


def train_supervised(data, init_state=None, stem="stl", epochs=100, batch_size=128,
                     lr=0.1, weight_decay=5e-4, amp=True, seed=0, log=print):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    trX, trY = data["train"]
    teX, teY = data["test"]
    trX, trY = trX.to(dev), trY.to(dev)

    backbone = load_backbone(init_state, stem, dev)
    model = nn.Sequential(backbone, nn.Linear(512, 10)).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay,
                          nesterov=True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and dev.type == "cuda")
    # standard supervised augmentation: crop + flip + mild colour jitter
    aug = MoCoV2Augment(scale=(0.35, 1.0), jitter=(0.2, 0.2, 0.2, 0.05), p_jitter=0.5,
                        p_gray=0.0, p_blur=0.0)
    steps = len(trX) // batch_size
    total = epochs * steps
    t0, it = time.time(), 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(trX), device=dev)
        for s in range(steps):
            for g in opt.param_groups:
                g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * it / total))
            idx = perm[s * batch_size:(s + 1) * batch_size]
            x = aug(trX[idx].float().div_(255))
            with torch.autocast(device_type=dev.type, enabled=scaler.is_enabled()):
                loss = F.cross_entropy(model(x), trY[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            it += 1
        if (ep + 1) % 20 == 0 or ep + 1 == epochs:
            acc = test_accuracy(model, teX, teY)
            log(f"  ep {ep + 1:3d}/{epochs}  loss {loss.item():.3f}  test acc {acc:.2f}%  "
                f"({time.time() - t0:.0f}s)")
    return model, test_accuracy(model, teX, teY)


@torch.no_grad()
def test_accuracy(model, X, Y, batch_size=512):
    dev = next(model.parameters()).device
    model.eval()
    correct = 0
    for i in range(0, len(X), batch_size):
        x = normalize(X[i:i + batch_size].to(dev).float().div_(255))
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            correct += (model(x).argmax(1) == Y[i:i + batch_size].to(dev)).sum().item()
    return correct / len(X) * 100
