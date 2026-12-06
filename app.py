import json
import logging
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from model import InvalidImageError, PlantDiseaseModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "efficientnet_b0_plant_disease.pth"
LABELS_PATH = BASE_DIR / "class_names.json"
DISPLAY_LABELS_PATH = BASE_DIR / "class_names_display.json"
DISEASE_INFO_PATH = BASE_DIR / "disease_info.json"
UNKNOWN_LABEL = "Unknown"

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "10"))

logger = logging.getLogger(__name__)


def load_display_class_names(expected: int) -> list[str] | None:
    """Return the friendly label list, or None if missing/invalid/misaligned."""
    if not DISPLAY_LABELS_PATH.exists():
        return None
    try:
        data = json.loads(DISPLAY_LABELS_PATH.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        logger.warning("Ignoring %s: invalid JSON", DISPLAY_LABELS_PATH.name)
        return None
    if not isinstance(data, list) or len(data) != expected:
        logger.warning("Ignoring %s: expected a list of %d names", DISPLAY_LABELS_PATH.name, expected)
        return None
    return [str(item) for item in data]


def load_disease_info() -> dict:
    """Per-class cause/symptoms/treatment text shown under a prediction, keyed by class name."""
    if not DISEASE_INFO_PATH.exists():
        return {}
    try:
        data = json.loads(DISEASE_INFO_PATH.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        logger.warning("Ignoring %s: invalid JSON", DISEASE_INFO_PATH.name)
        return {}
    return data if isinstance(data, dict) else {}


predictor = PlantDiseaseModel(MODEL_PATH, labels_path=LABELS_PATH)
CLASS_NAMES = predictor.get_class_names()
DISPLAY_NAMES = load_display_class_names(len(CLASS_NAMES))
DISPLAY_BY_LABEL = dict(zip(CLASS_NAMES, DISPLAY_NAMES or CLASS_NAMES))
SUPPORTED_CLASSES = [DISPLAY_BY_LABEL[name] for name in CLASS_NAMES if name != UNKNOWN_LABEL]
DISEASE_INFO = load_disease_info()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


@app.route("/")
def index():
    return render_template(
        "index.html",
        supported_classes=SUPPORTED_CLASSES,
        disease_info=DISEASE_INFO,
        max_upload_mb=MAX_UPLOAD_MB,
    )


@app.route("/health")
def health():
    return jsonify({"status": "ok", "device": str(predictor.device), "classes": len(CLASS_NAMES)})


@app.route("/predict", methods=["POST"])
def predict():
    file_storage = request.files.get("image")
    if file_storage is None:
        return jsonify({"error": "Missing image field"}), 400
    if file_storage.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        result = predictor.predict(file_storage.stream)
    except InvalidImageError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:  # pylint: disable=broad-except
        logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed due to a server error"}), 500

    result["display_label"] = DISPLAY_BY_LABEL.get(result["label"], result["label"])
    for item in result["probabilities"]:
        item["display_label"] = DISPLAY_BY_LABEL.get(item["label"], item["label"])
    return jsonify(result)


@app.errorhandler(RequestEntityTooLarge)
def too_large(_exc):
    return jsonify({"error": f"File is too large (max {MAX_UPLOAD_MB} MB)"}), 413


if __name__ == "__main__":
    # Debug mode exposes an interactive console; only enable it explicitly.
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )
