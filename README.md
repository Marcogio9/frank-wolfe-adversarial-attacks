# Frank-Wolfe Adversarial Attacks

A clean PyTorch implementation of **Frank-Wolfe (Conditional Gradient)** adversarial attacks on Convolutional Neural Networks, supporting **Standard Frank-Wolfe (FW)** (with optional momentum), **Away-Step Frank-Wolfe (ASFW)**, and **Pairwise Frank-Wolfe (PFW)** under $\ell_\infty$-norm perturbation constraints.

## Overview

Instead of projecting perturbations back onto the $\ell_\infty$ ball at every step (as in PGD), Frank-Wolfe methods use a **Linear Minimization Oracle (LMO)**:

$$s_t = x_t - \varepsilon \cdot \text{sign}(\nabla_x \mathcal{L}(x_t, y))$$

and take convex combinations within the feasible set, clamped to $[0, 1]$.

### Supported Attack Variants & Losses
- **Frank-Wolfe (`fw`)**: Classic conditional gradient with optional momentum ($\beta \in [0, 1)$).
- **Away-Step Frank-Wolfe (`asfw`)**: Maintains an active set of vertices to avoid zig-zagging along boundaries.
- **Pairwise Frank-Wolfe (`pfw`)**: Moves weight directly from an away vertex to the FW vertex.
- **Losses**:
  - *Untargeted*: `KLDivergenceToMaskedUniformLoss` (pushes predictions toward a uniform distribution over all classes except the original one).
  - *Targeted*: `KLDivergenceToTargetLoss` (pushes predictions toward a chosen target class).

### Supported Datasets
- `numbers`: MNIST digits (10 classes, $28 \times 28$)
- `fashion`: Fashion-MNIST (10 classes, $28 \times 28$)
- `chinese`: Chinese-MNIST (15 classes, $64 \times 64$)

## Project Structure

```text
.
├── src/
│   ├── __init__.py
│   ├── attacks.py      # FrankWolfeAttack, AwayStepFrankWolfeAttack, PairwiseFrankWolfeAttack
│   ├── data.py         # Dataset loading & preprocessing
│   ├── losses.py       # KL-divergence untargeted & targeted losses
│   └── models.py       # CustomCNN architecture, training, inference, evaluation
├── train.py            # CLI to train CustomCNN
├── evaluate.py         # CLI to evaluate clean test accuracy
├── attack.py           # CLI to run adversarial attacks
├── img/                # Experiment plots and visual examples
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Evaluate a Pre-trained Model
```bash
python evaluate.py --dataset numbers --weights numbers.pth
```

### 2. Run Adversarial Attacks
Untargeted Frank-Wolfe attack on MNIST (`numbers`):
```bash
python attack.py --dataset numbers --method fw --eps 0.05 --max-iter 20 --num-samples 100
```

Away-Step Frank-Wolfe with line search on Fashion-MNIST:
```bash
python attack.py --dataset fashion --method asfw --step-size ls --eps 0.05 --num-samples 100
```

Targeted Pairwise Frank-Wolfe on Chinese-MNIST (target class `5`):
```bash
python attack.py --dataset chinese --method pfw --eps 0.1 --target 5 --num-samples 50
```

### 3. Train a Model from Scratch
```bash
python train.py --dataset numbers --epochs 10 --lr 5e-4 --output numbers.pth
```

## Results & Visual Examples

### Attack Success Rate vs. Perturbation Strength ($\varepsilon$)

![Attack Success Rate vs Epsilon](img/epsilon.png)

### Adversarial Examples

![Adversarial Examples](img/examples.png)
