import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from torch.utils.data import DataLoader
from torchvision import datasets

from config import BATCH_SIZE, DEVICE, NUM_WORKERS, OUTPUT_DIR, TEST_DIR
from model_utils import build_transform, load_model


def main():
    if not TEST_DIR.is_dir():
        raise SystemExit("Test dataset not found. Run prepare_dataset.py first.")

    dataset = datasets.ImageFolder(TEST_DIR, transform=build_transform())
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
    model, saved_classes = load_model()
    if dataset.classes != saved_classes:
        raise SystemExit(
            f"Class mismatch. Dataset={dataset.classes}, model={saved_classes}"
        )

    y_true, y_pred = [], []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(DEVICE))
            y_pred.extend(logits.argmax(1).cpu().numpy().tolist())
            y_true.extend(labels.numpy().tolist())

    labels = list(range(len(saved_classes)))
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=saved_classes,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=saved_classes,
        output_dict=True,
        zero_division=0,
    )
    report_dict["accuracy"] = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {report_dict['accuracy']:.4f}")
    print(report_text)

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "classification_report.json").write_text(
        json.dumps(report_dict, indent=2)
    )

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    figure, axis = plt.subplots(figsize=(14, 12))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_xticks(range(len(saved_classes)), saved_classes, rotation=75, ha="right")
    axis.set_yticks(range(len(saved_classes)), saved_classes)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title("PlantVillage Confusion Matrix")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(figure)
    print(f"Evaluation files saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
