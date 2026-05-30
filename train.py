"""
CIFAR-10 Unified Training Script

Usage:
    python train.py --model mlp
    python train.py --model custom_cnn
    python train.py --model resnet50
    python train.py --model efficientnetv2s
"""

import os
import sys
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import (
    setup_device, get_cifar10_loaders,
    train_one_epoch, evaluate,
    save_curves, save_confusion_matrix, print_classification_report,
)
from src.models.mlp import MLP
from src.models.custom_cnn import CustomCNN
from src.models.resnet50 import build_resnet50
from src.models.efficientnetv2s import build_efficientnetv2s


# ============================================================
# 모델별 하이퍼파라미터 설정
# ============================================================

CONFIGS = {
    "mlp": {
        "batch_size": 128,
        "lr": 0.001,
        "num_epochs": 20,
        "weight_decay": 1e-4,
        "optimizer": "adam",
        "scheduler": None,
        "use_amp": False,
        "label_smoothing": 0.0,
        "transform": "cifar",
        "save_best": False,
        "seed": None,
        "num_workers": 2,
        "save_dir": "./results/mlp",
    },
    "custom_cnn": {
        "batch_size": 128,
        "lr": 0.001,
        "num_epochs": 30,
        "weight_decay": 1e-4,
        "optimizer": "adam",
        "scheduler": None,
        "use_amp": False,
        "label_smoothing": 0.0,
        "transform": "cifar",
        "save_best": False,
        "seed": None,
        "num_workers": 2,
        "save_dir": "./results/custom_cnn",
    },
    "resnet50": {
        "batch_size": 8,
        "lr": 1e-4,
        "num_epochs": 15,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "scheduler": None,
        "use_amp": False,
        "label_smoothing": 0.0,
        "transform": "imagenet",
        "save_best": False,
        "seed": None,
        "num_workers": 0,
        "save_dir": "./results/resnet50",
    },
    "efficientnetv2s": {
        "batch_size": 16,
        "lr": 3e-5,
        "num_epochs": 60,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "scheduler": "cosine",
        "use_amp": True,
        "label_smoothing": 0.1,
        "transform": "efficientnet",
        "save_best": True,
        "seed": 42,
        "num_workers": 0,
        "save_dir": "./results/efficientnetv2s",
    },
}


def build_model(model_name, device):
    if model_name == "mlp":
        return MLP().to(device)
    elif model_name == "custom_cnn":
        return CustomCNN().to(device)
    elif model_name == "resnet50":
        model, _ = build_resnet50(pretrained=True)
        return model.to(device)
    elif model_name == "efficientnetv2s":
        model, _ = build_efficientnetv2s(pretrained=True)
        return model.to(device)


def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 Training")
    parser.add_argument(
        "--model", required=True,
        choices=["mlp", "custom_cnn", "resnet50", "efficientnetv2s"],
        help="Model to train",
    )
    args = parser.parse_args()

    cfg = CONFIGS[args.model]
    model_name = args.model

    # Seed 설정
    if cfg["seed"] is not None:
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        torch.cuda.manual_seed_all(cfg["seed"])
    torch.backends.cudnn.benchmark = True

    device = setup_device()
    os.makedirs(cfg["save_dir"], exist_ok=True)

    print(f"\nModel      : {model_name}")
    print(f"Epochs     : {cfg['num_epochs']}")
    print(f"Batch size : {cfg['batch_size']}")
    print(f"LR         : {cfg['lr']}")
    print(f"Save dir   : {cfg['save_dir']}\n")

    # 데이터 로딩
    train_loader, test_loader = get_cifar10_loaders(
        cfg["transform"], cfg["batch_size"], cfg["num_workers"]
    )

    # 모델 생성
    model = build_model(model_name, device)

    # Loss / Optimizer / Scheduler
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    if cfg["optimizer"] == "adam":
        optimizer = optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    else:
        optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    scheduler = None
    if cfg["scheduler"] == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["num_epochs"])

    scaler = GradScaler(enabled=(device.type == "cuda")) if cfg["use_amp"] else None

    # ============================================================
    # Training Loop
    # ============================================================

    train_losses, test_losses = [], []
    train_accs,  test_accs   = [], []
    best_acc, best_epoch = 0.0, 0

    print("=" * 40)
    print("Start Training")
    print("=" * 40)

    for epoch in range(cfg["num_epochs"]):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        test_loss, test_acc, y_true, y_pred = evaluate(
            model, test_loader, criterion, device, cfg["use_amp"]
        )

        if scheduler:
            scheduler.step()

        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)

        lr_str = f"LR: {optimizer.param_groups[0]['lr']:.2e} | " if scheduler else ""
        print(
            f"Epoch [{epoch+1:02d}/{cfg['num_epochs']}] {lr_str}"
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
            f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%"
        )

        # Best 모델 저장 (EfficientNetV2-S)
        if cfg["save_best"] and test_acc > best_acc:
            best_acc, best_epoch = test_acc, epoch + 1
            torch.save(
                {
                    "epoch": best_epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_acc": best_acc,
                },
                os.path.join(cfg["save_dir"], f"{model_name}_best.pth"),
            )

    # ============================================================
    # 최종 평가
    # ============================================================

    final_loss, final_acc, y_true, y_pred = evaluate(
        model, test_loader, criterion, device, cfg["use_amp"]
    )

    print("\n" + "=" * 40)
    print("Final Test Result")
    print(f"Test Loss : {final_loss:.4f}")
    print(f"Test Acc  : {final_acc:.2f}%")
    if cfg["save_best"]:
        print(f"Best Acc  : {best_acc:.2f}% (epoch {best_epoch})")
    print("=" * 40)
    print_classification_report(y_true, y_pred)

    # 그래프 / Confusion Matrix 저장
    save_curves(train_losses, test_losses, train_accs, test_accs,
                cfg["num_epochs"], model_name, cfg["save_dir"])
    save_confusion_matrix(y_true, y_pred, model_name, cfg["save_dir"])

    # 최종 모델 저장
    save_path = os.path.join(cfg["save_dir"], f"{model_name}_cifar10.pth")
    if cfg["save_best"]:
        torch.save(
            {
                "epoch": cfg["num_epochs"],
                "model_state_dict": model.state_dict(),
                "final_acc": final_acc,
                "best_acc": best_acc,
            },
            save_path,
        )
    else:
        torch.save(model.state_dict(), save_path)

    print(f"\nSaved to: {cfg['save_dir']}/")


if __name__ == "__main__":
    main()
