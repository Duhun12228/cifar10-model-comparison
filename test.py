"""
CIFAR-10 Unified Test Script

Usage:
    python test.py --model mlp
    python test.py --model custom_cnn
    python test.py --model resnet50
    python test.py --model efficientnetv2s

    # 다른 체크포인트 경로 지정
    python test.py --model efficientnetv2s --checkpoint ./results/efficientnetv2s/v1/efficientnetv2s_best.pth
"""

import os
import sys
import argparse
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import (
    setup_device, get_cifar10_loaders, evaluate,
    save_confusion_matrix, print_classification_report,
)
from src.models.mlp import MLP
from src.models.custom_cnn import CustomCNN
from src.models.resnet50 import build_resnet50
from src.models.efficientnetv2s import build_efficientnetv2s


# ============================================================
# 모델별 기본 설정
# ============================================================

MODEL_META = {
    "mlp": {
        "transform": "cifar",
        "batch_size": 128,
        "use_amp": False,
        "label_smoothing": 0.0,
        "num_workers": 2,
        "checkpoint": "./results/mlp/mlp_cifar10.pth",
    },
    "custom_cnn": {
        "transform": "cifar",
        "batch_size": 128,
        "use_amp": False,
        "label_smoothing": 0.0,
        "num_workers": 2,
        "checkpoint": "./results/custom_cnn/custom_cnn_cifar10.pth",
    },
    "resnet50": {
        "transform": "imagenet",
        "batch_size": 8,
        "use_amp": False,
        "label_smoothing": 0.0,
        "num_workers": 0,
        "checkpoint": "./results/resnet50/resnet50_cifar10.pth",
    },
    "efficientnetv2s": {
        "transform": "efficientnet",
        "batch_size": 16,
        "use_amp": True,
        "label_smoothing": 0.1,
        "num_workers": 0,
        "checkpoint": "./results/efficientnetv2s/efficientnetv2s_best.pth",
    },
}


def load_model(model_name, checkpoint_path, device):
    if model_name == "mlp":
        model = MLP().to(device)
    elif model_name == "custom_cnn":
        model = CustomCNN().to(device)
    elif model_name == "resnet50":
        model, _ = build_resnet50(pretrained=False)
        model = model.to(device)
    elif model_name == "efficientnetv2s":
        model, _ = build_efficientnetv2s(pretrained=False)
        model = model.to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Checkpoint — epoch: {ckpt.get('epoch')}, best_acc: {ckpt.get('best_acc')}")
    else:
        model.load_state_dict(ckpt)

    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 Test")
    parser.add_argument(
        "--model", required=True,
        choices=["mlp", "custom_cnn", "resnet50", "efficientnetv2s"],
        help="Model to evaluate",
    )
    parser.add_argument(
        "--checkpoint", default=None,
        help="Override default checkpoint path",
    )
    args = parser.parse_args()

    meta = MODEL_META[args.model]
    ckpt_path = args.checkpoint or meta["checkpoint"]

    if not os.path.exists(ckpt_path):
        print(f"[ERROR] Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    device = setup_device()

    _, test_loader = get_cifar10_loaders(
        meta["transform"], meta["batch_size"], meta["num_workers"]
    )

    print(f"\nLoading {args.model} from: {ckpt_path}")
    model = load_model(args.model, ckpt_path, device)

    criterion = nn.CrossEntropyLoss(label_smoothing=meta["label_smoothing"])
    test_loss, test_acc, y_true, y_pred = evaluate(
        model, test_loader, criterion, device, meta["use_amp"]
    )

    print("\n" + "=" * 40)
    print(f"{args.model} Test Result")
    print(f"Test Loss : {test_loss:.4f}")
    print(f"Test Acc  : {test_acc:.2f}%")
    print("=" * 40)
    print_classification_report(y_true, y_pred)

    save_dir = os.path.dirname(ckpt_path)
    save_confusion_matrix(y_true, y_pred, args.model, save_dir)
    print(f"Confusion matrix saved to: {save_dir}/")


if __name__ == "__main__":
    main()
