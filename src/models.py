"""CNN model definition, training, and evaluation helpers."""

from pathlib import Path
from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader


class CustomCNN(nn.Module):
    """6-layer Convolutional Neural Network for grayscale image classification."""

    def __init__(self, input_shape: Tuple[int, int], output_size: int) -> None:
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=6, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=1, stride=1),
            nn.Conv2d(128, 64, kernel_size=2, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=2, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=1, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=1, stride=1),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, *input_shape)
            fc_input_size = self.conv_layers(dummy).view(1, -1).shape[1]

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(fc_input_size, 128),
            nn.ReLU(),
            nn.Linear(128, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_layers(x)
        return self.fc_layers(x)


def train_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    num_epochs: int = 10,
    device: torch.device | str = "cpu",
) -> None:
    """Train the model for a given number of epochs."""
    device = torch.device(device)
    model.train()
    for epoch in range(num_epochs):
        running_loss = 0.0
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / max(len(dataloader), 1)
        print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {avg_loss:.4f}")


def load_model(
    model_path: str | Path,
    input_shape: Tuple[int, int],
    output_size: int,
    device: torch.device | str = "cpu",
) -> CustomCNN:
    """Load a pre-trained CustomCNN checkpoint in evaluation mode."""
    device = torch.device(device)
    model = CustomCNN(input_shape=input_shape, output_size=output_size)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def infer(
    model: nn.Module,
    x: torch.Tensor,
    input_shape: Tuple[int, int],
    device: torch.device | str = "cpu",
    batch_size: int = 256,
) -> torch.Tensor:
    """Run batched inference and return predicted class indices."""
    device = torch.device(device)
    model.eval()
    preds = []
    with torch.no_grad():
        x_img = x.detach().to(dtype=torch.float32, device=device).view(-1, 1, *input_shape)
        for i in range(0, len(x_img), batch_size):
            outputs = model(x_img[i : i + batch_size])
            preds.append(torch.argmax(outputs, dim=1))
    return torch.cat(preds, dim=0)


def accuracy(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Compute classification accuracy."""
    assert len(y_true) == len(y_pred)
    return (y_true == y_pred).float().mean().item()
