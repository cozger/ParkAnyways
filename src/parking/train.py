"""Classifier training pipeline — fine-tunes EfficientNet-B3 for enforcement detection.

Two-stage approach:
  Stage 1: YOLO detects vehicles (no training needed, COCO pretrained)
  Stage 2: This module trains a classifier on cropped vehicle images

Usage:
    python -m parking.train --data ./dataset --epochs 50
    python -m parking.train --data ./dataset --epochs 50 --imgsz 300 --model efficientnet_b3
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

logger = logging.getLogger(__name__)

CLASS_NAMES = ["parking_enforcement", "car", "uncertain"]
NUM_CLASSES = len(CLASS_NAMES)


class VehicleCropDataset(Dataset):
    """Dataset for vehicle crop classification.

    Expects a directory structure:
        data_dir/
            parking_enforcement/
                img_001.jpg
                ...
            car/
                img_002.jpg
                ...
            uncertain/
                img_003.jpg
                ...
    """

    def __init__(self, data_dir: Path, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_dir = self.data_dir / class_name
            if not class_dir.exists():
                continue
            for img_path in sorted(class_dir.glob("*.jpg")):
                self.samples.append((img_path, class_idx))
            for img_path in sorted(class_dir.glob("*.png")):
                self.samples.append((img_path, class_idx))

        if not self.samples:
            logger.warning("No images found in %s", data_dir)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        from PIL import Image

        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

    def get_class_counts(self) -> dict[str, int]:
        counts = {name: 0 for name in CLASS_NAMES}
        for _, class_idx in self.samples:
            counts[CLASS_NAMES[class_idx]] += 1
        return counts

    def get_sample_weights(self) -> list[float]:
        """Compute per-sample weights for WeightedRandomSampler."""
        counts = [0] * NUM_CLASSES
        for _, class_idx in self.samples:
            counts[class_idx] += 1

        class_weights = [1.0 / max(c, 1) for c in counts]
        return [class_weights[class_idx] for _, class_idx in self.samples]


def build_transforms(input_size: int, is_train: bool) -> transforms.Compose:
    """Build augmentation pipeline."""
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            transforms.RandomRotation(degrees=5),
            transforms.RandomPerspective(distortion_scale=0.1, p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])


def build_model(model_name: str = "efficientnet_b3", pretrained: bool = True) -> nn.Module:
    """Build classifier model using timm."""
    import timm

    model = timm.create_model(model_name, pretrained=pretrained, num_classes=NUM_CLASSES)
    return model


def compute_class_weights(dataset: VehicleCropDataset) -> torch.Tensor:
    """Compute loss weights inversely proportional to class frequency."""
    counts = dataset.get_class_counts()
    total = sum(counts.values())
    if total == 0:
        return torch.ones(NUM_CLASSES)
    weights = []
    for name in CLASS_NAMES:
        c = max(counts[name], 1)
        weights.append(total / (NUM_CLASSES * c))
    return torch.tensor(weights, dtype=torch.float32)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> dict:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    per_class_correct = [0] * NUM_CLASSES
    per_class_total = [0] * NUM_CLASSES

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        for i in range(NUM_CLASSES):
            mask = labels == i
            per_class_correct[i] += predicted[mask].eq(labels[mask]).sum().item()
            per_class_total[i] += mask.sum().item()

    per_class_acc = {}
    for i, name in enumerate(CLASS_NAMES):
        if per_class_total[i] > 0:
            per_class_acc[name] = per_class_correct[i] / per_class_total[i]
        else:
            per_class_acc[name] = 0.0

    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
        "per_class_accuracy": per_class_acc,
    }


def export_onnx(model: nn.Module, output_path: Path, input_size: int = 300):
    """Export model to ONNX format for CPU inference."""
    model.eval()
    model.cpu()
    dummy_input = torch.randn(1, 3, input_size, input_size)
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17,
    )
    logger.info("Exported ONNX model to %s", output_path)


def train(
    data_dir: Path,
    output_dir: Path,
    model_name: str = "efficientnet_b3",
    input_size: int = 300,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    freeze_epochs: int = 5,
    patience: int = 10,
    device: str | None = None,
) -> dict:
    """Full training pipeline. Returns training history."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    logger.info("Training on device: %s", device)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Datasets
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    if not train_dir.exists():
        # Fallback: use data_dir directly (no split)
        train_dir = data_dir
        val_dir = data_dir
        logger.warning("No train/val split found, using same data for both")

    train_dataset = VehicleCropDataset(train_dir, transform=build_transforms(input_size, is_train=True))
    val_dataset = VehicleCropDataset(val_dir, transform=build_transforms(input_size, is_train=False))

    logger.info("Train samples: %d, Val samples: %d", len(train_dataset), len(val_dataset))
    logger.info("Class distribution (train): %s", train_dataset.get_class_counts())

    # Weighted sampler for class imbalance
    sample_weights = train_dataset.get_sample_weights()
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # Model
    model = build_model(model_name, pretrained=True).to(device)

    # Loss with class weights
    class_weights = compute_class_weights(train_dataset).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - freeze_epochs)

    history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        # Freeze/unfreeze backbone
        if epoch <= freeze_epochs:
            for name, param in model.named_parameters():
                if "classifier" not in name and "head" not in name and "fc" not in name:
                    param.requires_grad = False
        elif epoch == freeze_epochs + 1:
            for param in model.parameters():
                param.requires_grad = True
            # Lower LR for unfrozen backbone
            for pg in optimizer.param_groups:
                pg["lr"] = lr * 0.3

        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device)

        if epoch > freeze_epochs:
            scheduler.step()

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])

        logger.info(
            "Epoch %d/%d - train_loss: %.4f - val_loss: %.4f - val_acc: %.4f - %s",
            epoch, epochs,
            train_metrics["loss"], val_metrics["loss"], val_metrics["accuracy"],
            val_metrics.get("per_class_accuracy", {}),
        )

        # Early stopping
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            patience_counter = 0
            # Save best checkpoint
            torch.save(model.state_dict(), output_dir / "best.pt")
            logger.info("  -> New best model saved")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info("Early stopping at epoch %d", epoch)
                break

    # Load best model and export ONNX
    model.load_state_dict(torch.load(output_dir / "best.pt", weights_only=True))
    export_onnx(model, output_dir / "best.onnx", input_size)

    # Save training history
    (output_dir / "history.json").write_text(json.dumps(history, indent=2))

    return history


def main():
    parser = argparse.ArgumentParser(description="Train enforcement vehicle classifier")
    parser.add_argument("--data", type=Path, required=True, help="Dataset directory")
    parser.add_argument("--output", type=Path, default=Path("runs"), help="Output directory")
    parser.add_argument("--model", type=str, default="efficientnet_b3", help="timm model name")
    parser.add_argument("--imgsz", type=int, default=300, help="Input image size")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    train(
        data_dir=args.data,
        output_dir=args.output,
        model_name=args.model,
        input_size=args.imgsz,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        device=args.device,
    )


if __name__ == "__main__":
    main()
