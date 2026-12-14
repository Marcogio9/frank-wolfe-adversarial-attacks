"""CLI to evaluate a trained CustomCNN on the clean test set."""

import argparse
import torch

from src import DATASET_CLASSES, accuracy, infer, load_data, load_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CustomCNN on clean test data.")
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_CLASSES.keys()),
        default="numbers",
        help="Dataset to evaluate on.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to model weights (default: <dataset>.pth).",
    )
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_path = args.weights or f"{args.dataset}.pth"

    _, x_te, _, y_te = load_data(args.dataset, data_dir=args.data_dir, device=device)
    img_side = int(x_te.shape[1] ** 0.5)
    num_classes = len(DATASET_CLASSES[args.dataset])

    model = load_model(weights_path, input_shape=(img_side, img_side), output_size=num_classes, device=device)
    y_pred = infer(model, x_te, input_shape=(img_side, img_side), device=device)
    acc = accuracy(y_te, y_pred)
    print(f"[{args.dataset}] Clean test accuracy: {acc * 100:.2f}%")


if __name__ == "__main__":
    main()
