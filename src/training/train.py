from __future__ import annotations

import argparse
import json
import os
import pickle
from typing import Dict, Any, Tuple

import numpy as np

import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV

from src.config import DATA_URL, ARTIFACT_DIR, EDA_DIR
from src.preprocessing.pipeline import load_dataset, clean_and_prepare_features, split_and_scale
from src.interpretation.interpretation import (
    plot_feature_importance,
    plot_logistic_coefficients,
    extract_tree_feature_importances,
)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _plot_target_distribution(y: pd.Series, output_path: str) -> None:
    _ensure_dir(os.path.dirname(output_path))
    plt.figure(figsize=(7, 4))
    counts = y.value_counts().sort_index()
    sns.barplot(x=counts.index.map({0: "Benign (0)", 1: "Malignant (1)"}), y=counts.values, color="#b22222")
    plt.title("Target Variable Distribution")
    plt.xlabel("Diagnosis")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _plot_correlation_heatmap(X: pd.DataFrame, output_path: str) -> None:
    _ensure_dir(os.path.dirname(output_path))
    plt.figure(figsize=(13, 11))
    corr = X.corr()
    sns.heatmap(corr, cmap="coolwarm", center=0, square=False)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _plot_feature_relationships_topk(X: pd.DataFrame, y: pd.Series, feature_names: list[str], output_path: str, k: int = 6) -> None:
    _ensure_dir(os.path.dirname(output_path))
    # Correlate with y to find most relevant relationships (simple, fast, and safe for UI).
    corrs = X.corrwith(y)
    top = corrs.abs().sort_values(ascending=False).head(k).index.tolist()
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(12, 10))
    for i, feat in enumerate(top, start=1):
        plt.subplot(2, int(np.ceil(k / 2)), i)
        sns.histplot(data=X, x=feat, hue=y.map({0: "Benign", 1: "Malignant"}), bins=20, palette=["#2ecc71", "#b22222"])
        plt.title(feat)
        plt.tight_layout()

    plt.savefig(output_path, dpi=200)
    plt.close()


def _plot_confusion_matrix(cm: np.ndarray, class_names: list[str], output_path: str, title: str) -> None:
    _ensure_dir(os.path.dirname(output_path))
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", cbar=False)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(np.arange(len(class_names)) + 0.5, class_names)
    plt.yticks(np.arange(len(class_names)) + 0.5, class_names, rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _evaluate_model(model, X_test: np.ndarray, y_test: pd.Series) -> Dict[str, Any]:
    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report = classification_report(y_test, y_pred, labels=[0, 1], output_dict=True, zero_division=0)

    precision_1 = float(report["1"]["precision"])
    recall_1 = float(report["1"]["recall"])
    f1_1 = float(report["1"]["f1-score"])

    return {
        "accuracy": acc,
        "confusion_matrix": cm.tolist(),
        "precision_malignant": precision_1,
        "recall_malignant": recall_1,
        "f1_malignant": f1_1,
        "classification_report": report,
    }


def train_and_save(
    data_url: str = DATA_URL,
    test_size: float = 0.3,
    random_state: int = 42,
    output_dir: str = ARTIFACT_DIR,
    tune: bool = False,
    cv: bool = False,
) -> Dict[str, Any]:
    _ensure_dir(output_dir)
    _ensure_dir(EDA_DIR)

    # Load + clean
    df = load_dataset(data_url)
    raw_summary = {
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": [str(c) for c in df.columns],
        "missing_values": df.isna().sum().to_dict(),
    }

    X_df, y, feature_names = clean_and_prepare_features(df)
    clean_summary = {
        "shape": [int(X_df.shape[0]), int(X_df.shape[1])],
        "features": feature_names,
        "target_distribution": y.value_counts().to_dict(),
        # Keep it JSON-friendly for UI (describe returns floats).
        "feature_summary": X_df.describe().to_dict(),
    }

    data_summary = {"raw": raw_summary, "cleaned": clean_summary, "target_encoding": {"M": 1, "B": 0}}
    with open(os.path.join(output_dir, "data_summary.json"), "w", encoding="utf-8") as f:
        json.dump(data_summary, f, ensure_ascii=False, indent=2)

    # EDA (on raw features, before scaling)
    _plot_target_distribution(y, os.path.join(EDA_DIR, "target_distribution.png"))
    _plot_correlation_heatmap(X_df, os.path.join(EDA_DIR, "correlation_heatmap.png"))
    _plot_feature_relationships_topk(
        X_df,
        y,
        feature_names,
        os.path.join(EDA_DIR, "feature_relationships_topk.png"),
        k=6,
    )

    # Train/test split + scaling
    prepared = split_and_scale(X_df, y, test_size=test_size, random_state=random_state)
    X_train = prepared.X_train
    X_test = prepared.X_test
    y_train = prepared.y_train
    y_test = prepared.y_test
    scaler = prepared.scaler

    # Models
    models: Dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            solver="liblinear",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            random_state=random_state,
            class_weight="balanced",
        ),
        "SVM (RBF Kernel)": SVC(
            kernel="rbf",
            class_weight="balanced",
            random_state=random_state,
        ),
    }

    results: Dict[str, Any] = {"models": {}}

    # Optional tuning hook (kept conservative for speed).
    if tune:
        # Lightweight hyperparameter tuning for Random Forest.
        rf_base = models["Random Forest"]
        param_grid = {
            "n_estimators": [200, 400],
            "max_depth": [None, 5, 10],
            "min_samples_split": [2, 5],
        }
        grid = GridSearchCV(
            rf_base,
            param_grid=param_grid,
            scoring="f1",
            cv=3,
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        models["Random Forest"] = grid.best_estimator_
        results["tuning"] = {
            "random_forest_best_params": grid.best_params_,
            "random_forest_best_cv_f1": float(grid.best_score_),
        }

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        eval_metrics = _evaluate_model(model, X_test, y_test)

        # Optional cross-validation (on training set).
        if cv:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
            cv_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring="f1", n_jobs=-1)
            eval_metrics["cv_f1_malignant_mean"] = float(np.mean(cv_scores))
            eval_metrics["cv_f1_malignant_std"] = float(np.std(cv_scores))
            eval_metrics["cv_f1_scores"] = [float(x) for x in cv_scores]

        results["models"][model_name] = eval_metrics

        cm = np.array(eval_metrics["confusion_matrix"])
        _plot_confusion_matrix(
            cm,
            class_names=["Benign (0)", "Malignant (1)"],
            output_path=os.path.join(output_dir, "eda", f"confusion_{model_name.replace(' ', '_').replace('/', '-')}.png"),
            title=f"Confusion Matrix - {model_name}",
        )

    # Select best by F1 (malignant)
    best_name = None
    best_score = -1.0
    best_model = None
    for name, model in models.items():
        score = results["models"][name]["f1_malignant"]
        if score > best_score:
            best_score = score
            best_name = name
            best_model = model

    assert best_name is not None and best_model is not None
    results["best_model_name"] = best_name
    results["best_f1_malignant"] = best_score
    results["feature_names"] = feature_names
    results["data_url_used"] = data_url

    # Save best model + scaler (pickle)
    with open(os.path.join(output_dir, "model.pkl"), "wb") as f:
        pickle.dump(best_model, f)
    with open(os.path.join(output_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(output_dir, "feature_names.json"), "w", encoding="utf-8") as f:
        json.dump(feature_names, f, ensure_ascii=False)
    with open(os.path.join(output_dir, "model_name.txt"), "w", encoding="utf-8") as f:
        f.write(best_name)

    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Interpretation plots
    logistic_model = models["Logistic Regression"]
    coef = logistic_model.coef_[0]
    plot_logistic_coefficients(
        coef,
        feature_names,
        output_path=os.path.join(output_dir, "eda", "logistic_coefficients_top10.png"),
        top_n=10,
        title="Logistic Regression Coefficients (Top 10)",
    )

    rf_model = models["Random Forest"]
    tree_importances = extract_tree_feature_importances(rf_model)
    if tree_importances is not None:
        # Save top features for UI highlight (no need to re-read images).
        rf_top_idx = np.argsort(tree_importances)[::-1][:10]
        rf_top = [
            {"feature": feature_names[i], "importance": float(tree_importances[i])}
            for i in rf_top_idx
        ]

        plot_feature_importance(
            tree_importances,
            feature_names,
            output_path=os.path.join(output_dir, "eda", "random_forest_feature_importance_top10.png"),
            top_n=10,
            title="Random Forest Feature Importance (Top 10)",
        )

        # UI expects a single "feature importance graph".
        # If best model is RF, use that; otherwise use RF's importance as the most intuitive tree-based view.
        plot_feature_importance(
            tree_importances,
            feature_names,
            output_path=os.path.join(EDA_DIR, "feature_importance.png"),
            top_n=12,
            title="Feature Importance (Top Features)",
        )

        # Logistic coefficients highlight
        coef_arr = np.asarray(coef, dtype=float).ravel()
        log_top_idx = np.argsort(np.abs(coef_arr))[::-1][:10]
        log_top = [
            {
                "feature": feature_names[i],
                "coefficient": float(coef_arr[i]),
                "direction": "Malignant more likely" if coef_arr[i] > 0 else "Benign more likely",
            }
            for i in log_top_idx
        ]

        with open(os.path.join(output_dir, "interpretation.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "random_forest_top_features": rf_top,
                    "logistic_top_coefficients": log_top,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ML models and persist the best estimator.")
    parser.add_argument("--data-url", type=str, default=DATA_URL, help="CSV/URL to dataset.")
    parser.add_argument("--test-size", type=float, default=0.3, help="Test set size (e.g. 0.2).")
    parser.add_argument("--random-state", type=int, default=42, help="Reproducibility random seed.")
    parser.add_argument("--output-dir", type=str, default=ARTIFACT_DIR, help="Where to save model artifacts.")
    parser.add_argument("--tune", action="store_true", help="Enable a lightweight tuning mode.")
    parser.add_argument("--cv", action="store_true", help="Run cross-validation (training set) for each model.")
    args = parser.parse_args()

    train_and_save(
        data_url=args.data_url,
        test_size=args.test_size,
        random_state=args.random_state,
        output_dir=args.output_dir,
        tune=args.tune,
        cv=args.cv,
    )


if __name__ == "__main__":
    main()

