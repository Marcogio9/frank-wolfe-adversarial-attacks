"""Dataset loading and preprocessing utilities."""

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch

DATASET_CLASSES: Dict[str, List[str]] = {
    "numbers": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
    "fashion": [
        "T-shirt",
        "Trouser",
        "Pullover",
        "Dress",
        "Coat",
        "Sandal",
        "Shirt",
        "Sneaker",
        "Bag",
        "Ankle boot",
    ],
    "chinese": [
        "零",
        "一",
        "二",
        "三",
        "四",
        "五",
        "六",
        "七",
        "八",
        "九",
        "十",
        "百",
        "千",
        "万",
        "亿",
    ],
}


def load_data(
    dataset_name: str,
    data_dir: str | Path = "data",
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load and preprocess train/test splits for numbers, fashion, or chinese MNIST.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test) on the requested device.
        Images are flattened and normalized to [0, 1].
    """
    if dataset_name not in DATASET_CLASSES:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. Choose from: {list(DATASET_CLASSES.keys())}"
        )

    base = Path(data_dir) / dataset_name
    train_df = pd.read_csv(base / f"{dataset_name}-mnist_train.csv")
    test_df = pd.read_csv(base / f"{dataset_name}-mnist_test.csv")

    if dataset_name == "chinese":
        train_df = train_df.iloc[:, :-1]
        test_df = test_df.iloc[:, :-1]

    tr = torch.tensor(train_df.values, dtype=torch.float32)
    te = torch.tensor(test_df.values, dtype=torch.float32)

    if dataset_name in ("fashion", "numbers"):
        x_tr, y_tr = tr[:, 1:] / 255.0, tr[:, 0]
        x_te, y_te = te[:, 1:] / 255.0, te[:, 0]
    else:  # chinese
        x_tr, y_tr = tr[:, :4096] / 255.0, tr[:, 4096]
        x_te, y_te = te[:, :4096] / 255.0, te[:, 4096]
        for idx, val in enumerate([100, 1000, 10000, 100000000]):
            y_tr[y_tr == val] = idx + 11
            y_te[y_te == val] = idx + 11

    device = torch.device(device)
    return (
        x_tr.to(device),
        x_te.to(device),
        y_tr.to(dtype=torch.int64, device=device),
        y_te.to(dtype=torch.int64, device=device),
    )
