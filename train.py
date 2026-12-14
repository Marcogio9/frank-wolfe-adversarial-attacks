"""CLI to train CustomCNN on MNIST, Fashion-MNIST, or Chinese-MNIST."""

import argparse
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from src import CustomCNN, DATASET_CLASSES, load_data, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CustomCNN on a dataset.")
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_CLASSES.keys()),
        default="numbers",
        help="Dataset to train on (default: numbers).",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size.")
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (default: 5e-4 for numbers, 1e-3 otherwise).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output checkpoint path (default: <dataset>.pth).",
    )
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    x_tr, _, y_tr, _ = load_data(args.dataset, data_dir=args.data_dir, device=device)
    img_side = int(x_tr.shape[1] ** 0.5)
    num_classes = len(DATASET_CLASSES[args.dataset])

    lr = args.lr if args.lr is not None else (5e-4 if args.dataset == "numbers" else 1e-3)
    save_path = args.output or f"{args.dataset}.pth"

    dataset = TensorDataset(x_tr.view(-1, 1, img_side, img_side), y_tr.long())
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = CustomCNN(input_shape=(img_side, img_side), output_size=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_model(model, dataloader, criterion, optimizer, num_epochs=args.epochs, device=device)
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")


if __name__ == "__main__":
    main()
