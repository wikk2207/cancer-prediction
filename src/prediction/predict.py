from __future__ import annotations

import json
import os
import pickle
from typing import Dict, Any, Optional, Tuple, List

import numpy as np

from src.config import ARTIFACT_DIR


def _artifact_path(model_dir: str, filename: str) -> str:
    return os.path.join(model_dir, filename)


def load_artifacts(model_dir: str = ARTIFACT_DIR) -> Dict[str, Any]:
    model_path = _artifact_path(model_dir, "model.pkl")
    scaler_path = _artifact_path(model_dir, "scaler.pkl")
    feature_names_path = _artifact_path(model_dir, "feature_names.json")
    model_name_path = _artifact_path(model_dir, "model_name.txt")

    if not (os.path.exists(model_path) and os.path.exists(scaler_path) and os.path.exists(feature_names_path)):
        raise FileNotFoundError(
            "Missing model artifacts. Run the training script to create model.pkl/scaler.pkl/feature_names.json."
        )

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    with open(feature_names_path, "r", encoding="utf-8") as f:
        feature_names = json.load(f)

    model_name = None
    if os.path.exists(model_name_path):
        model_name = open(model_name_path, "r", encoding="utf-8").read().strip()

    return {
        "model": model,
        "scaler": scaler,
        "feature_names": feature_names,
        "model_name": model_name,
        "model_dir": model_dir,
    }


def _prepare_feature_vector(features: Dict[str, float], feature_names: List[str]) -> np.ndarray:
    x = []
    for name in feature_names:
        if name not in features:
            raise ValueError(f"Missing feature: {name}")
        x.append(features[name])
    return np.asarray(x, dtype=float).reshape(1, -1)


def predict_single(features: Dict[str, float], artifacts: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    artifacts = artifacts or load_artifacts()
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    feature_names = artifacts["feature_names"]

    x_raw = _prepare_feature_vector(features, feature_names)
    x_scaled = scaler.transform(x_raw)

    y_pred = model.predict(x_scaled)[0]

    prob_malignant = None
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(x_scaled)[0]
            # y is encoded as 1 = malignant
            # scikit-learn proba order matches model.classes_
            classes = getattr(model, "classes_", np.array([0, 1]))
            if 1 in classes:
                prob_malignant = float(proba[list(classes).index(1)])
        except Exception:
            prob_malignant = None

    result = {
        "y_pred": int(y_pred),
        "label": "Malignant (Cancerous)" if int(y_pred) == 1 else "Benign (Non-Cancerous)",
        "prob_malignant": prob_malignant,
        "model_name": artifacts.get("model_name"),
    }
    return result

