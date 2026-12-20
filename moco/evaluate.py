"""Feature extraction and weighted kNN evaluation (the 'kNN monitor')."""
import torch
import torch.nn.functional as F

from .augment import normalize


@torch.no_grad()
def extract_features(backbone, images_uint8, batch_size=512, device=None, amp=True):
    """images_uint8: [N,3,96,96] uint8 (CPU or GPU). Returns L2-normalised float [N,512] on device."""
    device = device or next(backbone.parameters()).device
    was_training = backbone.training
    backbone.eval()
    feats = []
    for i in range(0, len(images_uint8), batch_size):
        x = images_uint8[i:i + batch_size].to(device, non_blocking=True).float().div_(255)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            f = backbone(normalize(x))
        feats.append(F.normalize(f.float(), dim=1))
    backbone.train(was_training)
    return torch.cat(feats)


@torch.no_grad()
def knn_predict(feat, bank, bank_labels, num_classes=10, k=200, t=0.1, chunk=1024):
    """Weighted kNN (Wu et al. 2018). feat [B,D], bank [N,D] (both normalised)."""
    preds = []
    for i in range(0, len(feat), chunk):
        sim = feat[i:i + chunk] @ bank.T                       # [b,N]
        w, idx = sim.topk(k, dim=1)
        lbl = bank_labels[idx]                                 # [b,k]
        w = (w / t).exp()
        scores = torch.zeros(len(lbl), num_classes, device=feat.device)
        scores.scatter_add_(1, lbl, w)
        preds.append(scores.argmax(1))
    return torch.cat(preds)


def knn_accuracy(backbone, train_x, train_y, test_x, test_y, k=200, t=0.1):
    dev = next(backbone.parameters()).device
    bank = extract_features(backbone, train_x)
    feat = extract_features(backbone, test_x)
    pred = knn_predict(feat, bank, train_y.to(dev), k=k, t=t)
    return (pred == test_y.to(dev)).float().mean().item() * 100
