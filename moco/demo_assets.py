"""Pre-compute everything the demo needs (run once on Colab, after training).

For every saved snapshot (epoch 0 = random init ... epoch 200 = final MoCo):
  * 512-d features of the 13k labelled images (8k test + 5k train)
  * a 2-D UMAP of the 8k test features
The UMAPs are aligned to the final one with an orthogonal Procrustes rotation,
so moving the epoch slider in the demo does not make the map spin around.
Everything goes into one .npz file; the demo then runs on a CPU in real time.
"""
import numpy as np
import torch

from .data import STL10_CLASSES
from .evaluate import extract_features
from .linear import load_backbone


def _align(src, ref):
    """Rotate/reflect + scale `src` (n,2) onto `ref` (n,2)."""
    from scipy.linalg import orthogonal_procrustes
    a = (src - src.mean(0)) / src.std()
    b = (ref - ref.mean(0)) / ref.std()
    R, _ = orthogonal_procrustes(a, b)
    return (a @ R).astype(np.float32)


def export_demo_assets(storage, data, stem, epochs, out_path="demo_assets.npz", seed=0, log=print):
    import umap

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teX, teY = data["test"]
    trX, trY = data["train"]
    images = torch.cat([teX, trX])            # first n_test rows = test set (used for the map)
    labels = torch.cat([teY, trY]).numpy()
    n_test = len(teX)

    eps, feats, coords = [], [], []
    for ep in epochs:
        state = storage.load(f"backbone_ep{ep:03d}.pt")
        if state is None:
            log(f"  ep {ep}: snapshot yok, atlanıyor")
            continue
        f = extract_features(load_backbone(state, stem, dev), images).cpu()
        xy = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine",
                       random_state=seed).fit_transform(f[:n_test].numpy())
        eps.append(ep)
        feats.append(f.half().numpy())
        coords.append(xy.astype(np.float32))
        log(f"  ep {ep}: özellikler {tuple(f.shape)}, UMAP bitti")

    ref = coords[-1]
    coords = [_align(c, ref) for c in coords]
    np.savez(out_path,
             images=images.permute(0, 2, 3, 1).contiguous().numpy(),   # [N,96,96,3] uint8
             labels=labels, n_test=n_test, epochs=np.array(eps),
             feats=np.stack(feats), coords=np.stack(coords),
             classes=np.array(STL10_CLASSES), stem=np.array(stem))
    log(f"kaydedildi: {out_path}")
    return out_path
