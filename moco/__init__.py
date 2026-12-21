"""MoCo v2 on STL-10 — YZ5511 final project."""
from .data import load_stl10, STL10_CLASSES, STL10_MEAN, STL10_STD
from .augment import MoCoV2Augment, normalize
from .model import MoCo, Encoder, SplitBatchNorm, resnet18_backbone
from .evaluate import extract_features, knn_predict, knn_accuracy
from .storage import RunStorage
from .train import Config, train
from .linear import linear_probe, load_backbone, backbone_state_from_checkpoint
from .supervised import train_supervised, test_accuracy
from .demo_assets import export_demo_assets

__all__ = [
    "load_stl10", "STL10_CLASSES", "STL10_MEAN", "STL10_STD",
    "MoCoV2Augment", "normalize",
    "MoCo", "Encoder", "SplitBatchNorm", "resnet18_backbone",
    "extract_features", "knn_predict", "knn_accuracy",
    "RunStorage", "Config", "train",
    "linear_probe", "load_backbone", "backbone_state_from_checkpoint",
    "train_supervised", "test_accuracy", "export_demo_assets",
]
