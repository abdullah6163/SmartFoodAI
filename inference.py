# inference.py (FINAL – old template, new project)

import os
import json
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# =========================
# PATHS (NEW PROJECT)
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH  = os.path.join(MODELS_DIR, "mobilenet_best_finetuned.keras")
LABELS_PATH = os.path.join(MODELS_DIR, "class_indices.json")

IMG_SIZE = (224,224)

_model = None
_idx_to_class = None


def load_model_and_labels():
    """Lazy-load model and index→class mapping."""
    global _model, _idx_to_class

    if _model is None:
        print("Loading model from:", MODEL_PATH)
        _model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    if _idx_to_class is None:
        print("Loading class indices from:", LABELS_PATH)
        with open(LABELS_PATH, "r") as f:
            mapping = json.load(f)
        _idx_to_class = {int(k): v for k, v in mapping.items()}

    return _model, _idx_to_class


def _preprocess_image_path(image_path: str):
    """Load & preprocess image exactly like training."""
    img = Image.open(image_path).convert("RGB")
    img = img.resize(IMG_SIZE)

    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)

    # IMPORTANT: MobileNetV2 preprocessing
    arr = preprocess_input(arr)
    return arr


def predict_food(image_path: str, unknown_threshold: float = 0.4, top_k: int = 5):
    """
    Predict food class from an image file path.

    Returns a dict:
    {
      "class_name": str,
      "confidence": float,
      "is_unknown": bool,
      "top_classes": [str,...],
      "top_probs": [float,...]
    }
    """
    model, idx_to_class = load_model_and_labels()
    x = _preprocess_image_path(image_path)

    preds = model.predict(x, verbose=0)
    probs = preds[0]

    # Top-k
    top_indices = probs.argsort()[::-1][:top_k]
    top_classes = [idx_to_class[i] for i in top_indices]
    top_probs   = [float(probs[i]) for i in top_indices]

    top1_class = top_classes[0]
    top1_prob  = top_probs[0]

    is_unknown = top1_prob < unknown_threshold

    return {
        "class_name": top1_class,
        "confidence": top1_prob,
        "is_unknown": is_unknown,
        "top_classes": top_classes,
        "top_probs": top_probs,
    }
