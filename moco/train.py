"""Resumable MoCo v2 training loop with a kNN monitor.

Run it from a notebook:
    cfg = Config(run_name="moco_main", epochs=200)
    history = train(cfg, storage, data)
If the Colab session dies, run the same cell again: it continues from last.pt.
"""
import math
import time
from dataclasses import dataclass, field, asdict

import torch

from .augment import MoCoV2Augment
from .evaluate import knn_accuracy
from .model import MoCo


@dataclass
class Config:
    run_name: str = "moco_main"
    # optimisation
    epochs: int = 200
    batch_size: int = 256
    lr: float = 0.06
    momentum: float = 0.9
    weight_decay: float = 5e-4
    # MoCo
    moco_dim: int = 128
    moco_k: int = 4096          # queue size (number of negatives) — multiple of batch_size
    moco_m: float = 0.99        # momentum of the key encoder
    moco_t: float = 0.1         # softmax temperature
    mlp: bool = True            # MoCo v2 projection head
    bn_splits: int = 8          # Shuffle-BN simulation on one GPU
    stem: str = "stl"
    # monitoring / saving
    knn_every: int = 5
    knn_k: int = 200
    knn_t: float = 0.1
    save_every: int = 5
    snapshot_epochs: tuple = (0, 10, 25, 50, 100, 150, 200)   # backbones kept for visualisation
    max_minutes: float = 0  # >0: stop cleanly after this many minutes (before Colab kicks you out)
    amp: bool = True
    data_on_gpu: bool = True
    seed: int = 0


def build_model(cfg):
    return MoCo(cfg.moco_dim, cfg.moco_k, cfg.moco_m, cfg.moco_t, cfg.mlp, cfg.stem, cfg.bn_splits)


def _lr_at(cfg, epoch):
    return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * epoch / cfg.epochs))


def train(cfg, storage, data, device=None, log=print):
    """data: dict from load_stl10 with 'unlabeled', 'train', 'test'."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    assert cfg.moco_k % cfg.batch_size == 0, "moco_k must be a multiple of batch_size"

    # ---- data: pre-training uses unlabeled (100k) + train (5k) images, no labels
    X = torch.cat([data["unlabeled"][0], data["train"][0]])
    X = X.to(device) if cfg.data_on_gpu else X.pin_memory() if device.type == "cuda" else X
    trX, trY = data["train"]
    teX, teY = data["test"]
    steps = len(X) // cfg.batch_size
    log(f"pre-training images: {len(X)}  steps/epoch: {steps}  device: {device}")

    model = build_model(cfg).to(device)
    opt = torch.optim.SGD(model.encoder_q.parameters(), lr=cfg.lr,
                          momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    aug = MoCoV2Augment()

    # ---- resume
    start_epoch, history = 0, []
    ck = storage.load("last.pt", map_location=device)
    if ck is not None:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, history = ck["epoch"], ck["history"]
        log(f"resumed from epoch {start_epoch}")
    else:
        storage.save_json(asdict(cfg), "config.json")
    if start_epoch == 0 and 0 in cfg.snapshot_epochs:
        storage.save(model.backbone.state_dict(), "backbone_ep000.pt")

    t_session = time.time()
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        lr = _lr_at(cfg, epoch)
        for g in opt.param_groups:
            g["lr"] = lr
        perm = torch.randperm(len(X), device=X.device)
        t0, tot_loss, tot_acc = time.time(), 0.0, 0.0
        for s in range(steps):
            idx = perm[s * cfg.batch_size:(s + 1) * cfg.batch_size]
            x = X[idx].to(device, non_blocking=True).float().div_(255)
            im_q, im_k = aug(x), aug(x)                      # two random views of each image
            with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                loss, acc = model(im_q, im_k)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += loss.item()
            tot_acc += acc.item()
        ep = epoch + 1
        rec = {"epoch": ep, "loss": tot_loss / steps, "inst_acc": 100 * tot_acc / steps,
               "lr": lr, "epoch_sec": time.time() - t0}
        if ep % cfg.knn_every == 0 or ep == cfg.epochs or ep == 1:
            rec["knn_acc"] = knn_accuracy(model.backbone, trX, trY, teX, teY, cfg.knn_k, cfg.knn_t)
        history.append(rec)
        log(f"ep {ep:3d}/{cfg.epochs} loss {rec['loss']:.3f} inst-acc {rec['inst_acc']:5.1f}% "
            f"lr {lr:.4f} {rec['epoch_sec']:.0f}s" +
            (f"  kNN {rec['knn_acc']:.2f}%" if "knn_acc" in rec else ""))

        if ep in cfg.snapshot_epochs:
            storage.save(model.backbone.state_dict(), f"backbone_ep{ep:03d}.pt")
        out_of_time = cfg.max_minutes > 0 and (time.time() - t_session) / 60 > cfg.max_minutes
        if ep % cfg.save_every == 0 or ep == cfg.epochs or out_of_time:
            storage.save({"model": model.state_dict(), "opt": opt.state_dict(),
                          "scaler": scaler.state_dict(), "epoch": ep, "history": history,
                          "config": asdict(cfg)}, "last.pt")
            storage.save_json(history, "history.json")
        if out_of_time:
            log(f"stopping after {cfg.max_minutes} min — run the cell again in a new session to continue")
            break

    if history and history[-1]["epoch"] == cfg.epochs:
        storage.save(model.backbone.state_dict(), "backbone_final.pt")
    return model, history


def speed_test(cfg, device=None, n_steps=20):
    """Time a few training steps on random data -> estimated minutes per epoch."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    opt = torch.optim.SGD(model.encoder_q.parameters(), lr=cfg.lr, momentum=0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    aug = MoCoV2Augment()
    x = torch.rand(cfg.batch_size, 3, 96, 96, device=device)

    def step():
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            loss, _ = model(aug(x), aug(x))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(3):
        step()  # warm-up
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n_steps):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    sec_per_step = (time.time() - t0) / n_steps
    steps_per_epoch = 105_000 // cfg.batch_size
    min_per_epoch = sec_per_step * steps_per_epoch / 60
    mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else float("nan")
    print(f"{sec_per_step * 1000:.0f} ms/step  ->  ~{min_per_epoch:.1f} min/epoch  "
          f"->  200 epochs ≈ {min_per_epoch * 200 / 60:.1f} h   (peak GPU mem {mem:.1f} GB)")
    return min_per_epoch
