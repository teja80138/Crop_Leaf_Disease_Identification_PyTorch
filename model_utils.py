from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

from config import DEVICE, IMAGE_SIZE, MODEL_PATH


def build_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run train.py first."
        )

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    class_names = checkpoint.get("class_names")
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(class_names, list) or not class_names or not state_dict:
        raise RuntimeError(f"Invalid model checkpoint at {MODEL_PATH}.")

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(class_names))
    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()
    return model, class_names


def predict_pil_image(model, class_names, image):
    tensor = build_transform()(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu()

    index = int(probabilities.argmax().item())
    scores = [
        {"name": name, "score": float(score) * 100}
        for name, score in zip(class_names, probabilities)
    ]
    scores.sort(key=lambda item: item["score"], reverse=True)
    return {
        "label": class_names[index],
        "confidence": float(probabilities[index]) * 100,
        "scores": scores,
    }


def predict_image(path):
    model, class_names = load_model()
    with Image.open(Path(path)) as image:
        return predict_pil_image(model, class_names, image)
