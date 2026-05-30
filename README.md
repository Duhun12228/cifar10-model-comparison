# CIFAR-10 Model Comparison

A deep learning project that trains and evaluates multiple architectures on the CIFAR-10 dataset, from a simple MLP baseline to state-of-the-art EfficientNetV2-S.

## Models

| Model | Type | Epochs | Optimizer | Key Technique |
|-------|------|--------|-----------|---------------|
| MLP | Baseline | 20 | Adam | Dropout |
| Custom CNN | From scratch | 30 | Adam | BatchNorm + Dropout |
| ResNet-50 | Transfer learning | 15 | AdamW | Pretrained ImageNet |
| EfficientNetV2-S | Transfer learning | 60 | AdamW | AMP + CosineAnnealing + RandAugment |

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) — 60,000 images across 10 classes (32×32 RGB).  
Downloaded automatically via `torchvision` on first run.

## Project Structure

```
carAI/
├── src/
│   ├── models/
│   │   ├── mlp.py
│   │   ├── custom_cnn.py
│   │   ├── resnet50.py
│   │   └── efficientnetv2s.py
│   └── utils.py          # shared dataloader, train/eval loop, plotting
├── train.py              # unified training entry point
├── test.py               # unified evaluation entry point
├── results/
│   ├── mlp/
│   ├── custom_cnn/
│   ├── resnet50/
│   └── efficientnetv2s/
│       ├── v1/
│       ├── v2/
│       └── simple/
├── requirements.txt
└── .gitignore
```

> **Note:** `.pth` model weights are excluded from this repository (see `.gitignore`).

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Train

```bash
python train.py --model mlp
python train.py --model custom_cnn
python train.py --model resnet50
python train.py --model efficientnetv2s
```

Results (loss/accuracy curves, confusion matrix, model weights) are saved to `results/<model>/`.

## Test

```bash
python test.py --model mlp
python test.py --model custom_cnn
python test.py --model resnet50
python test.py --model efficientnetv2s

# Use a specific checkpoint
python test.py --model efficientnetv2s --checkpoint ./results/efficientnetv2s/v2/efficientnetv2s_best.pth
```

## Results

Training curves and confusion matrices are available in the `results/` directory.

| Model | Test Accuracy |
|-------|:-------------:|
| MLP | — |
| Custom CNN | — |
| ResNet-50 | — |
| EfficientNetV2-S | — |

## Tech Stack

- Python 3.x
- PyTorch + torchvision
- scikit-learn
- matplotlib
