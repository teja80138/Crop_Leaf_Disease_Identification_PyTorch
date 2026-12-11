import os
from pathlib import Path

from flask import Flask, render_template, request
from PIL import Image, UnidentifiedImageError

from model_utils import load_model, predict_pil_image


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
_model_cache = None


def get_model():
    global _model_cache
    if _model_cache is None:
        _model_cache = load_model()
    return _model_cache


def display_name(class_name):
    crop, separator, condition = class_name.partition("___")
    if separator:
        condition = condition.replace("_", " ")
        return f"{crop} — {condition}"
    return class_name.replace("_", " ")


@app.route("/", methods=["GET", "POST"])
def index():
    prediction, error = None, None
    if request.method == "POST":
        uploaded = request.files.get("leaf_image")
        if not uploaded or not uploaded.filename:
            error = "Please choose an image."
        elif Path(uploaded.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
            error = "Upload a JPG, JPEG, PNG, or WEBP image."
        else:
            try:
                with Image.open(uploaded.stream) as image:
                    result = predict_pil_image(*get_model(), image)
                prediction = {
                    "label": display_name(result["label"]),
                    "confidence": result["confidence"],
                    "scores": [
                        {
                            "name": display_name(score["name"]),
                            "score": score["score"],
                        }
                        for score in result["scores"]
                    ],
                }
            except (UnidentifiedImageError, OSError):
                error = "The uploaded file could not be read as an image."
            except FileNotFoundError as exc:
                error = str(exc)
    return render_template(
        "index.html", prediction=prediction, error=error
    )


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "5000")),
        debug=False,
    )
