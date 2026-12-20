"""STL-10 loading as uint8 tensors.

The whole dataset is kept as a single uint8 tensor [N, 3, 96, 96] so it can live
on the GPU (~2.9 GB for unlabeled+train). Augmentation is then done on the GPU,
which avoids the 2-CPU bottleneck of free Colab.
"""
import time
import numpy as np
import torch

STL10_CLASSES = ["airplane", "bird", "car", "cat", "deer",
                 "dog", "horse", "monkey", "ship", "truck"]
# Per-channel mean / std of STL-10 (values in [0, 1])
STL10_MEAN = (0.4467, 0.4398, 0.4066)
STL10_STD = (0.2603, 0.2566, 0.2713)


def load_stl10(root="/content/data", splits=("unlabeled", "train", "test"), download=True):
    """Return {split: (images_uint8 [N,3,96,96], labels_long [N])}.

    Labels of the 'unlabeled' split are all -1.
    The first call downloads ~2.6 GB from Stanford (a few minutes on Colab).
    """
    from torchvision.datasets import STL10

    out = {}
    t0 = time.time()
    for i, split in enumerate(splits):
        ds = STL10(root, split=split, download=(download and i == 0))
        x = torch.from_numpy(np.ascontiguousarray(ds.data))  # uint8 [N,3,96,96]
        y = torch.from_numpy(np.asarray(ds.labels)).long()
        out[split] = (x, y)
        del ds
        print(f"  {split:10s}: {tuple(x.shape)}  ({time.time() - t0:.0f}s)")
    return out
