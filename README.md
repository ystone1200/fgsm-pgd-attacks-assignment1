# Adversarial Attacks on Neural Networks

Reliable and Trustworthy AI - Assignment #1

## Overview

This project implements adversarial attack methods (FGSM, PGD) on MNIST and CIFAR-10 classifiers.

### Attack Methods
- **FGSM (Targeted / Untargeted)**: Single-step gradient-based attack
- **PGD (Targeted / Untargeted)**: Iterative multi-step attack with eps-ball projection

### Models
- **MNIST**: Custom 3-layer CNN with BatchNorm (Test Acc: ~99%)
- **CIFAR-10**: Custom 4-block CNN with BatchNorm and Data Augmentation (Test Acc: ~88%)

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run training and attacks
```bash
python test.py
```

This will automatically:
1. Download datasets (MNIST, CIFAR-10)
2. Train both models
3. Run all 4 attacks with eps values (0.05, 0.1, 0.2, 0.3)
4. Print attack success rates (1000 samples per attack)
5. Save visualizations to `results/` directory

## Project Structure

```
├── models.py          # MNIST and CIFAR-10 model definitions + training functions
├── attacks.py         # FGSM and PGD attack implementations
├── test.py            # Main script - runs training, attacks, and visualization
├── requirements.txt   # Python dependencies
├── results/           # Saved visualization PNGs
└── README.md
```

## Requirements

- Python 3.13
- PyTorch 2.11.0
- torchvision 0.26.0
- matplotlib 3.10.8
- numpy 2.4.3
- pillow 12.1.1
