import argparse
import json
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import MobileNet_V2_Weights

from config import (
    BATCH_SIZE,
    DEVICE,
    EPOCHS,
    IMAGE_SIZE,
    LEARNING_RATE,
    MODEL_DIR,
    MODEL_PATH,
    NUM_WORKERS,
    OUTPUT_DIR,
    SEED,
    TRAIN_DIR,
    VAL_DIR,
)


def build_transforms():
    train = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(
            brightness=0.12, contrast=0.12, saturation=0.08
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    evaluation = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    return train, evaluation


def main():
    parser = argparse.ArgumentParser(description="Train the PlantVillage classifier.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise SystemExit("Epochs and batch size must be positive, and learning rate must be > 0.")
    if not TRAIN_DIR.is_dir() or not VAL_DIR.is_dir():
        raise SystemExit("Prepared data not found. Run prepare_dataset.py first.")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    train_transform, evaluation_transform = build_transforms()
    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    val_dataset = datasets.ImageFolder(VAL_DIR, transform=evaluation_transform)
    class_names = train_dataset.classes
    if class_names != val_dataset.classes:
        raise SystemExit(
            f"Train/validation class mismatch: "
            f"{class_names} != {val_dataset.classes}"
        )
    if len(class_names) < 2:
        raise SystemExit("At least two classes are required.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    weights = None if args.no_pretrained else MobileNet_V2_Weights.DEFAULT
    model = models.mobilenet_v2(weights=weights)
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    model.classifier[1] = nn.Linear(model.last_channel, len(class_names))
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.classifier.parameters(), lr=args.learning_rate
    )
    best_val_loss = float("inf")
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    print(f"Device: {DEVICE}")
    print(f"Classes ({len(class_names)}): {class_names}")
    for epoch in range(args.epochs):
        model.train()
        train_loss_sum, train_correct, train_total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * labels.size(0)
            train_correct += (logits.argmax(1) == labels).sum().item()
            train_total += labels.size(0)

        model.eval()
        val_loss_sum, val_correct, val_total = 0.0, 0, 0
        with torch.inference_mode():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss_sum += loss.item() * labels.size(0)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        metrics = {
            "train_loss": train_loss_sum / max(train_total, 1),
            "val_loss": val_loss_sum / max(val_total, 1),
            "train_acc": train_correct / max(train_total, 1),
            "val_acc": val_correct / max(val_total, 1),
        }
        for key, value in metrics.items():
            history[key].append(value)
        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} | "
            f"train loss {metrics['train_loss']:.4f}, "
            f"acc {metrics['train_acc']:.3f} | "
            f"val loss {metrics['val_loss']:.4f}, "
            f"acc {metrics['val_acc']:.3f}"
        )

        if metrics["val_loss"] < best_val_loss:
            best_val_loss = metrics["val_loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "image_size": IMAGE_SIZE,
                    "model_name": "mobilenet_v2",
                },
                MODEL_PATH,
            )

    (OUTPUT_DIR / "training_history.json").write_text(
        json.dumps(history, indent=2)
    )
    for metric in ("loss", "acc"):
        figure, axis = plt.subplots()
        axis.plot(history[f"train_{metric}"], label=f"train_{metric}")
        axis.plot(history[f"val_{metric}"], label=f"val_{metric}")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(metric)
        axis.legend()
        figure.tight_layout()
        figure.savefig(OUTPUT_DIR / f"{metric}_curve.png", dpi=150)
        plt.close(figure)
    print(f"Best model checkpoint saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
