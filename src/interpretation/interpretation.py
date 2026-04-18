from __future__ import annotations

from typing import Any, Optional, List

import numpy as np
import matplotlib.pyplot as plt


def _ensure_dir(path: str) -> None:
    import os

    os.makedirs(path, exist_ok=True)


def plot_feature_importance(
    importances: np.ndarray,
    feature_names: List[str],
    output_path: str,
    top_n: int = 10,
    title: str = "Feature Importance",
) -> None:
    _ensure_dir(str(output_path).rsplit("\\", 1)[0].rsplit("/", 1)[0])

    idx = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in idx]
    top_importances = importances[idx]

    # Horizontal bar chart is easier to read with long feature names.
    plt.figure(figsize=(11, 6))
    colors = ["#b22222"] * len(top_features)
    plt.barh(range(len(top_features)), top_importances[::-1], color=colors[::-1])
    plt.yticks(range(len(top_features)), top_features[::-1])
    plt.title(title, fontsize=14)
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_logistic_coefficients(
    coefficients: np.ndarray,
    feature_names: List[str],
    output_path: str,
    top_n: int = 10,
    title: str = "Logistic Regression Coefficients (|Impact|)",
) -> None:
    _ensure_dir(str(output_path).rsplit("\\", 1)[0].rsplit("/", 1)[0])

    coef = np.asarray(coefficients).ravel()
    idx = np.argsort(np.abs(coef))[::-1][:top_n]
    top_features = [feature_names[i] for i in idx]
    top_values = coef[idx]

    colors = ["#b22222" if v > 0 else "#2ecc71" for v in top_values]

    plt.figure(figsize=(11, 6))
    plt.barh(range(len(top_features)), top_values[::-1], color=colors[::-1])
    plt.yticks(range(len(top_features)), top_features[::-1])
    plt.title(title, fontsize=14)
    plt.xlabel("Coefficient (positive -> Malignant more likely)")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def extract_tree_feature_importances(model: Any) -> Optional[np.ndarray]:
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_, dtype=float)
    return None

