import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

import streamlit as st
import pandas as pd

# Ensure the project root is on PYTHONPATH so `import src...` works
# when Streamlit runs this file from the `app/` folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROJECT_TITLE, THEME, MEDICAL_IMAGES, EDA_DIR, ARTIFACT_DIR, FEATURE_DESCRIPTIONS
from src.prediction.predict import load_artifacts, predict_single


st.set_page_config(page_title=PROJECT_TITLE, layout="wide")


def _inject_css() -> None:
    css = f"""
    <style>
      html, body, [class*="stApp"] {{
        background-color: {THEME["bg"]};
        color: {THEME["text"]};
      }}
      .block-container {{
        padding-top: 1.2rem;
      }}
      .stCard {{
        background-color: {THEME["card_bg"]};
        border: 1px solid rgba(245,245,220,0.08);
        border-radius: 14px;
      }}
      .title {{
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: 0.2px;
      }}
      .subtitle {{
        color: {THEME["muted"]};
        margin-top: 0.35rem;
        margin-bottom: 1rem;
      }}
      .accent {{
        color: {THEME["accent"]};
      }}
      div[data-testid="stMarkdownContainer"] p {{
        line-height: 1.4;
      }}
      .stButton>button {{
        background-color: {THEME["accent"]};
        color: {THEME["text"]};
        border: 1px solid rgba(178,34,34,0.45);
        border-radius: 12px;
        padding: 0.55rem 1.2rem;
        font-weight: 700;
      }}
      .result-danger {{
        background: rgba(178,34,34,0.14);
        border: 1px solid rgba(178,34,34,0.55);
        border-radius: 14px;
        padding: 1rem;
      }}
      .result-success {{
        background: rgba(46,204,113,0.14);
        border: 1px solid rgba(46,204,113,0.45);
        border-radius: 14px;
        padding: 1rem;
      }}
      .metric {{
        padding: 1rem;
        border-radius: 14px;
        background-color: {THEME["card_bg"]};
        border: 1px solid rgba(245,245,220,0.08);
      }}
      .label {{
        color: {THEME["muted"]};
        font-size: 0.9rem;
      }}
      .value {{
        font-size: 1.6rem;
        font-weight: 800;
        margin-top: 0.2rem;
      }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


@st.cache_resource
def _get_artifacts() -> Dict[str, Any]:
    return load_artifacts(ARTIFACT_DIR)


def _load_metrics() -> Dict[str, Any]:
    metrics_path = os.path.join(ARTIFACT_DIR, "metrics.json")
    if not os.path.exists(metrics_path):
        return {}
    import json

    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_json(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    import json

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_data_summary() -> Dict[str, Any]:
    return _load_json(os.path.join(ARTIFACT_DIR, "data_summary.json"))


def _load_interpretation() -> Dict[str, Any]:
    return _load_json(os.path.join(ARTIFACT_DIR, "interpretation.json"))


def _img(path: str) -> Optional[str]:
    return path if os.path.exists(path) else None


def _render_feature_inputs(feature_names: List[str], artifacts: Dict[str, Any]) -> Dict[str, float]:
    chunks = [feature_names[i::3] for i in range(3)]
    cols = st.columns(3, gap="large")

    out: Dict[str, float] = {}
    for col, names in zip(cols, chunks):
        with col:
            for name in names:
                desc = FEATURE_DESCRIPTIONS.get(name, "")
                out[name] = st.number_input(
                    label=f"{name}",
                    value=0.0,
                    format="%.4f",
                    help=desc,
                )
    return out


def page_predict() -> None:
    st.image(MEDICAL_IMAGES["banner"], width="stretch")
    st.markdown(f"<div class='title'>{PROJECT_TITLE}</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='subtitle'>Modern machine-learning inference for breast cancer diagnosis (educational/demo purposes).</div>",
        unsafe_allow_html=True,
    )

    try:
        artifacts = _get_artifacts()
    except FileNotFoundError:
        st.error("Model artifacts not found. Run `python -m src.training.train` first to generate `model.pkl`.")
        return

    feature_names: List[str] = artifacts["feature_names"]

    with st.form("predict_form", border=False):
        st.markdown("### Patient Feature Inputs")
        inputs = _render_feature_inputs(feature_names, artifacts)

        submitted = st.form_submit_button("Predict Diagnosis")
        if submitted:
            with st.spinner("Analyzing input features with the trained model..."):
                result = predict_single(inputs, artifacts=artifacts)

            if result["y_pred"] == 1:
                st.markdown(
                    f"<div class='result-danger'><div class='label'>Diagnosis</div><div class='value'>Malignant (Cancerous)</div></div>",
                    unsafe_allow_html=True,
                )
                st.image(MEDICAL_IMAGES["malignant"], caption="Malignant indicator image (illustrative).", width="stretch")
            else:
                st.markdown(
                    f"<div class='result-success'><div class='label'>Diagnosis</div><div class='value'>Benign (Non-Cancerous)</div></div>",
                    unsafe_allow_html=True,
                )
                st.image(MEDICAL_IMAGES["benign"], caption="Benign indicator image (illustrative).", width="stretch")

            if result.get("prob_malignant") is not None:
                st.info(f"Estimated probability of Malignant: {result['prob_malignant']:.4f}")

    with st.expander("What these features mean"):
        rows = [{"Feature": fn, "Description": FEATURE_DESCRIPTIONS.get(fn, "")} for fn in feature_names]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def page_dashboard() -> None:
    metrics = _load_metrics()
    data_summary = _load_data_summary()
    interpretation = _load_interpretation()

    if metrics:
        best_name = metrics.get("best_model_name")
        best_f1 = metrics.get("best_f1_malignant")
        st.markdown("### Model Summary")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown(
                f"<div class='metric'><div class='label'>Best Model</div><div class='value'>{best_name}</div></div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"<div class='metric'><div class='label'>Best F1 (Malignant)</div><div class='value'>{best_f1:.4f}</div></div>",
                unsafe_allow_html=True,
            )

    if data_summary:
        st.markdown("### Data Overview (Cleaned Dataset)")
        clean = data_summary.get("cleaned", {})
        raw = data_summary.get("raw", {})
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            st.markdown(
                f"<div class='metric'><div class='label'>Raw Rows</div><div class='value'>{raw.get('shape', [0, 0])[0]}</div></div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"<div class='metric'><div class='label'>Cleaned Rows</div><div class='value'>{clean.get('shape', [0, 0])[0]}</div></div>",
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"<div class='metric'><div class='label'>Features</div><div class='value'>{clean.get('shape', [0, 0])[1]}</div></div>",
                unsafe_allow_html=True,
            )

        with st.expander("Summary statistics (cleaned features)"):
            st.json(clean.get("feature_summary", {}))

    st.markdown("### Visualization Dashboard")
    colA, colB = st.columns(2, gap="large")

    td = _img(os.path.join(EDA_DIR, "target_distribution.png"))
    ch = _img(os.path.join(EDA_DIR, "correlation_heatmap.png"))
    fi = _img(os.path.join(EDA_DIR, "feature_importance.png"))

    with colA:
        if td:
            st.image(td, caption="Target distribution (Benign vs Malignant).", width="stretch")
        if fi:
            st.image(fi, caption="Feature importance (tree-based top influential features).", width="stretch")

    with colB:
        if ch:
            st.image(ch, caption="Correlation heatmap of the features.", width="stretch")
        fr = _img(os.path.join(EDA_DIR, "feature_relationships_topk.png"))
        if fr:
            st.image(fr, caption="Feature relationships (top correlated features).", width="stretch")

    if interpretation:
        st.markdown("### Model Interpretation (Feature Influence)")
        left, right = st.columns(2, gap="large")

        rf_top = interpretation.get("random_forest_top_features", [])
        log_top = interpretation.get("logistic_top_coefficients", [])

        with left:
            st.markdown("#### Tree-based Feature Importance (Random Forest)")
            if rf_top:
                df_rf = pd.DataFrame(rf_top).sort_values("importance", ascending=False)
                st.dataframe(df_rf, width="stretch", hide_index=True)
            else:
                st.caption("No feature importance artifacts found.")

        with right:
            st.markdown("#### Logistic Regression Coefficients (Top Influences)")
            if log_top:
                df_log = pd.DataFrame(log_top).sort_values(by="coefficient", key=lambda s: s.abs(), ascending=False)
                st.dataframe(df_log, width="stretch", hide_index=True)
            else:
                st.caption("No coefficient artifacts found.")

        # Charts for interpretation (premium visuals).
        chart1, chart2 = st.columns(2, gap="large")
        rf_chart = _img(os.path.join(EDA_DIR, "random_forest_feature_importance_top10.png"))
        log_chart = _img(os.path.join(EDA_DIR, "logistic_coefficients_top10.png"))
        with chart1:
            if rf_chart:
                st.image(rf_chart, caption="Random Forest importance (Top 10).", width="stretch")
        with chart2:
            if log_chart:
                st.image(log_chart, caption="Logistic coefficients (Top 10).", width="stretch")


def page_model_performance() -> None:
    metrics = _load_metrics()
    if not metrics:
        st.warning("No `metrics.json` found. Run training to generate performance metrics and charts.")
        return

    st.markdown("### Accuracy & Classification Metrics")
    model_rows = []
    for model_name, m in metrics["models"].items():
        model_rows.append(
            {
                "Model": model_name,
                "Accuracy": m["accuracy"],
                "Precision (Malignant)": m["precision_malignant"],
                "Recall (Malignant)": m["recall_malignant"],
                "F1 (Malignant)": m["f1_malignant"],
            }
        )
    st.dataframe(pd.DataFrame(model_rows), width="stretch", hide_index=True)

    st.markdown("### Confusion Matrices")
    for model_name in metrics["models"].keys():
        fname = f"confusion_{model_name.replace(' ', '_').replace('/', '-')}.png"
        path = os.path.join(ARTIFACT_DIR, "eda", fname)
        if os.path.exists(path):
            st.image(path, caption=f"Confusion Matrix - {model_name}", width="stretch")


def page_about() -> None:
    st.markdown("### About This System")
    st.markdown(
        """
        This application demonstrates a real-world machine-learning workflow:
        data cleaning, feature scaling, training multiple classifiers, model selection, and inference.

        Important:
        - This is not a medical device and is for educational/demo purposes only.
        - Always consult qualified clinicians and use validated medical software for real decisions.
        """
    )

    st.markdown("### How Predictions Work")
    st.markdown(
        """
        User inputs are standardized using the saved `StandardScaler`, then passed into the trained model.
        The model outputs a malignancy label:
        - **Malignant (Cancerous)** or
        - **Benign (Non-Cancerous)**
        """
    )

    st.markdown("### Why Feature Scaling Matters")
    st.markdown(
        """
        Many ML models (especially Logistic Regression and SVM) are sensitive to the scale of input features.
        StandardScaler transforms each feature to have zero mean and unit variance, improving numerical stability
        and helping the model learn meaningful decision boundaries.
        """
    )

    st.markdown("### Built For Demonstration")
    st.markdown(
        """
        The dashboard includes EDA visuals (target distribution, correlation heatmap) and model interpretation
        (feature importance / coefficients) to help explain how the model behaves.
        """
    )


def main() -> None:
    _inject_css()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Predict", "Dashboard", "Model Performance", "About"],
        index=0,
    )

    if page == "Predict":
        page_predict()
    elif page == "Dashboard":
        page_dashboard()
    elif page == "Model Performance":
        page_model_performance()
    else:
        page_about()


if __name__ == "__main__":
    main()

