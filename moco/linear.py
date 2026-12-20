"""Linear probe and helpers to load a pre-trained backbone.

Linear probe = freeze the encoder, train only one linear layer on the 5k labelled
STL-10 images, report accuracy on the 8k test images. Features are extracted once
(no augmentation), so a full probe takes seconds. Weight decay is picked on a
held-out 20% of the training set, then the probe is refit on all 5k images.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import resnet18_backbone


def load_backbone(state_dict, stem="stl", device=None):
    """Build a plain ResNet-18 backbone (normal BN) and load pre-trained weights."""
    net = resnet18_backbone(stem, bn_splits=1)
    if state_dict is not None:
        net.load_state_dict(state_dict)
    return net.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def backbone_state_from_checkpoint(ck):
    """Extract the query backbone weights from a full last.pt checkpoint."""
    pre = "encoder_q.backbone."
    return {k[len(pre):]: v for k, v in ck["model"].items() if k.startswith(pre)}


def _fit(X, Y, wd, epochs, lr, num_classes, seed):
    torch.manual_seed(seed)
    clf = nn.Linear(X.shape[1], num_classes).to(X.device)
    opt = torch.optim.Adam(clf.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):  # full-batch: 5k x 512 fits trivially
        opt.zero_grad()
        F.cross_entropy(clf(X), Y).backward()
        opt.step()
        sched.step()
    return clf


@torch.no_grad()
def _acc(clf, X, Y):
    return (clf(X).argmax(1) == Y).float().mean().item() * 100


def linear_probe(train_f, train_y, test_f, test_y, wds=(0, 1e-5, 1e-4, 1e-3, 1e-2),
                 epochs=500, lr=1e-2, val_frac=0.2, num_classes=10, seed=0):
    dev = train_f.device
    train_y, test_y = train_y.to(dev), test_y.to(dev)
    mu, sd = train_f.mean(0), train_f.std(0) + 1e-6
    Xtr, Xte = (train_f - mu) / sd, (test_f - mu) / sd

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(Xtr), generator=g).to(dev)
    n_val = int(len(Xtr) * val_frac)
    va, tr = perm[:n_val], perm[n_val:]
    val_acc = {wd: _acc(_fit(Xtr[tr], train_y[tr], wd, epochs, lr, num_classes, seed),
                        Xtr[va], train_y[va]) for wd in wds}
    best = max(val_acc, key=val_acc.get)
    clf = _fit(Xtr, train_y, best, epochs, lr, num_classes, seed)
    return {"test_acc": _acc(clf, Xte, test_y), "best_wd": best, "val_acc": val_acc}
