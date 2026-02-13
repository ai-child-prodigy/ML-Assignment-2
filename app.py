"""
ML Assignment 2 — Interactive Classification Dashboard
=======================================================
Streamlit web app that trains six classifiers on the Breast Cancer
Wisconsin (Diagnostic) dataset and lets users explore metrics,
confusion matrices, classification reports, and upload custom CSVs.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
)

# ═══════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="ML Classification Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #e8ecf1 50%, #f0f2f5 100%);
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }
    div[data-testid="stMetric"] label {
        color: #64748b !important;
        font-size: 0.85rem !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #1e293b !important;
        font-size: 1.6rem !important;
        font-weight: 700;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e2e8f0;
    }

    /* Headers */
    h1, h2, h3 {
        color: #1e293b !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        color: #64748b;
        padding: 10px 20px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
        color: white !important;
        border: none !important;
    }

    /* Dataframes */
    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
    }

    /* Info boxes */
    .info-box {
        background: #eef2ff;
        border: 1px solid #c7d2fe;
        border-radius: 10px;
        padding: 16px;
        margin: 8px 0;
        color: #3730a3;
    }
    .success-box {
        background: #ecfdf5;
        border: 1px solid #a7f3d0;
        border-radius: 10px;
        padding: 16px;
        margin: 8px 0;
        color: #065f46;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════════
#  DATA & MODEL TRAINING  (cached so it runs only once)
# ═══════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_and_train():
    """Load data, train all 6 models, return everything the app needs."""
    # ── Data ────────────────────────────────────────────────────────
    raw = load_breast_cancer()
    X = pd.DataFrame(raw.data, columns=raw.feature_names)
    y = pd.Series(raw.target, name="target")
    target_names = list(raw.target_names)  # ['malignant', 'benign']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X.columns, index=X_train.index
    )
    X_test_sc = pd.DataFrame(
        scaler.transform(X_test), columns=X.columns, index=X_test.index
    )

    # ── Models ──────────────────────────────────────────────────────
    models = {
        "Logistic Regression": LogisticRegression(max_iter=10000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes (Gaussian)": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=200, eval_metric="logloss", random_state=42, verbosity=0
        ),
    }

    results = {}
    trained = {}

    for name, mdl in models.items():
        mdl.fit(X_train_sc, y_train)
        y_pred = mdl.predict(X_test_sc)
        y_prob = (
            mdl.predict_proba(X_test_sc)[:, 1]
            if hasattr(mdl, "predict_proba")
            else None
        )

        metrics = {
            "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
            "AUC":       round(roc_auc_score(y_test, y_prob), 4) if y_prob is not None else None,
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1 Score":  round(f1_score(y_test, y_pred, zero_division=0), 4),
            "MCC":       round(matthews_corrcoef(y_test, y_pred), 4),
        }
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)

        results[name] = {"metrics": metrics, "confusion_matrix": cm, "report": report}
        trained[name] = mdl

    return (
        raw, X, y, target_names,
        X_train_sc, X_test_sc, y_train, y_test,
        scaler, results, trained,
    )


(
    raw_data, X_full, y_full, target_names,
    X_train_sc, X_test_sc, y_train, y_test,
    scaler, results, trained_models,
) = load_and_train()

MODEL_NAMES = list(results.keys())


# ═══════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🧠 ML Dashboard")
    st.markdown("---")
    selected_model = st.selectbox("**Select a Model**", MODEL_NAMES)
    st.markdown("---")

    # CSV Uploader
    st.markdown("### 📤 Upload Test Data")
    st.caption(
        "Upload a CSV with the same 30 feature columns. "
        "Optionally include a `target` column for evaluation."
    )
    uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])

    # Sample test data download
    st.markdown("---")
    st.markdown("### 📥 Download Sample")
    test_download = X_test_sc.copy()
    test_download["target"] = y_test.values
    st.download_button(
        "⬇ Sample Test CSV",
        data=test_download.to_csv(index=False),
        file_name="sample_test_data.csv",
        mime="text/csv",
    )


# ═══════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(cm, labels):
    """Return a matplotlib figure with a styled confusion-matrix heatmap."""
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor("#f5f7fa")
    ax.set_facecolor("#f5f7fa")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.8,
        linecolor="#f5f7fa",
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_xlabel("Predicted", color="#1e293b", fontsize=11)
    ax.set_ylabel("Actual", color="#1e293b", fontsize=11)
    ax.tick_params(colors="#1e293b")
    plt.tight_layout()
    return fig


def plot_metrics_comparison(results_dict):
    """Return a grouped-bar chart comparing all models across metrics."""
    metric_keys = ["Accuracy", "AUC", "Precision", "Recall", "F1 Score", "MCC"]
    model_names = list(results_dict.keys())
    short_names = [n.replace("Naive Bayes (Gaussian)", "Naive Bayes")
                     .replace("K-Nearest Neighbors", "KNN")
                     .replace("Logistic Regression", "Log Reg")
                   for n in model_names]

    data = {k: [results_dict[m]["metrics"][k] for m in model_names] for k in metric_keys}
    x = np.arange(len(model_names))
    width = 0.12

    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor("#f5f7fa")
    ax.set_facecolor("#f5f7fa")

    colors = ["#4f46e5", "#7c3aed", "#ec4899", "#10b981", "#f59e0b", "#06b6d4"]
    for i, (metric, color) in enumerate(zip(metric_keys, colors)):
        ax.bar(x + i * width, data[metric], width, label=metric, color=color, alpha=0.88)

    ax.set_xticks(x + width * 2.5)
    ax.set_xticklabels(short_names, color="#1e293b", fontsize=10)
    ax.set_ylabel("Score", color="#1e293b")
    ax.set_ylim(0, 1.12)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8,
              facecolor="#ffffff", edgecolor="#e2e8f0", labelcolor="#1e293b")
    ax.tick_params(colors="#1e293b")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.15, color="#94a3b8")
    plt.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════
#  MAIN CONTENT — TABS
# ═══════════════════════════════════════════════════════════════════════

st.markdown("# 🧠 ML Classification Dashboard")
st.markdown(
    "*Breast Cancer Wisconsin (Diagnostic) — 6 models  ·  6 metrics  ·  Interactive exploration*"
)
st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Dataset Overview", "🏆 Model Comparison", "🔍 Model Details", "📤 Predict"]
)

# ── TAB 1: DATASET OVERVIEW ────────────────────────────────────────────
with tab1:
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Instances", X_full.shape[0])
    col2.metric("Features", X_full.shape[1])
    col3.metric("Classes", len(target_names))

    st.markdown("#### Class Distribution")
    class_counts = y_full.value_counts().sort_index()
    dist_df = pd.DataFrame({
        "Class": [target_names[i] for i in class_counts.index],
        "Count": class_counts.values,
        "Percentage": (class_counts.values / len(y_full) * 100).round(1),
    })
    st.dataframe(dist_df, use_container_width=True, hide_index=True)

    st.markdown("#### Feature Statistics")
    st.dataframe(X_full.describe().T.round(3), use_container_width=True)

    st.markdown("#### Sample Rows")
    st.dataframe(X_full.head(10), use_container_width=True)


# ── TAB 2: MODEL COMPARISON ───────────────────────────────────────────
with tab2:
    st.markdown("### Comparison Table")
    comparison_rows = []
    for name, res in results.items():
        row = {"Model": name}
        row.update(res["metrics"])
        comparison_rows.append(row)
    comp_df = pd.DataFrame(comparison_rows)
    st.dataframe(
        comp_df.style.highlight_max(
            subset=["Accuracy", "AUC", "Precision", "Recall", "F1 Score", "MCC"],
            color="rgba(102,126,234,0.35)",
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Metrics Bar Chart")
    st.pyplot(plot_metrics_comparison(results))

    # Best model callout
    best_model = comp_df.loc[comp_df["Accuracy"].idxmax(), "Model"]
    best_acc = comp_df["Accuracy"].max()
    st.markdown(
        f'<div class="success-box">🏆 <strong>Best Accuracy:</strong> '
        f"<strong>{best_model}</strong> — {best_acc:.2%}</div>",
        unsafe_allow_html=True,
    )

# ── TAB 3: MODEL DETAILS ──────────────────────────────────────────────
with tab3:
    st.markdown(f"### 🔍 {selected_model}")

    res = results[selected_model]

    # Metric cards
    m = res["metrics"]
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Accuracy", f"{m['Accuracy']:.4f}")
    c2.metric("AUC", f"{m['AUC']:.4f}" if m["AUC"] else "N/A")
    c3.metric("Precision", f"{m['Precision']:.4f}")
    c4.metric("Recall", f"{m['Recall']:.4f}")
    c5.metric("F1 Score", f"{m['F1 Score']:.4f}")
    c6.metric("MCC", f"{m['MCC']:.4f}")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### Confusion Matrix")
        st.pyplot(plot_confusion_matrix(res["confusion_matrix"], target_names))

    with col_right:
        st.markdown("#### Classification Report")
        report = res["report"]
        report_df = pd.DataFrame(report).T
        # Keep only the meaningful rows
        report_df = report_df.loc[
            [t for t in report_df.index if t not in ("accuracy",)]
        ]
        report_df = report_df.round(4)
        st.dataframe(report_df, use_container_width=True)


# ── TAB 4: PREDICT (CSV UPLOAD) ───────────────────────────────────────
with tab4:
    st.markdown("### 📤 Upload Test Data & Predict")
    if uploaded_file is not None:
        try:
            user_df = pd.read_csv(uploaded_file)
            st.markdown(
                f'<div class="info-box">✅ Uploaded <strong>{user_df.shape[0]}</strong> '
                f"rows × <strong>{user_df.shape[1]}</strong> columns</div>",
                unsafe_allow_html=True,
            )

            has_target = "target" in user_df.columns
            feature_cols = [c for c in user_df.columns if c != "target"]

            # Check that feature columns match
            missing = set(X_full.columns) - set(feature_cols)
            if missing:
                st.error(
                    f"Missing features in uploaded CSV: {missing}. "
                    "Please ensure the CSV has the same 30 feature columns."
                )
            else:
                X_upload = user_df[list(X_full.columns)]
                X_upload_sc = pd.DataFrame(
                    scaler.transform(X_upload), columns=X_full.columns
                )

                model = trained_models[selected_model]
                preds = model.predict(X_upload_sc)
                pred_labels = [target_names[p] for p in preds]

                out_df = user_df.copy()
                out_df["Prediction"] = pred_labels
                st.markdown(f"**Predictions using: {selected_model}**")
                st.dataframe(out_df, use_container_width=True)

                if has_target:
                    y_true_upload = user_df["target"]
                    y_prob_upload = (
                        model.predict_proba(X_upload_sc)[:, 1]
                        if hasattr(model, "predict_proba")
                        else None
                    )
                    upload_metrics = {
                        "Accuracy":  round(accuracy_score(y_true_upload, preds), 4),
                        "AUC":       round(roc_auc_score(y_true_upload, y_prob_upload), 4) if y_prob_upload is not None else None,
                        "Precision": round(precision_score(y_true_upload, preds, zero_division=0), 4),
                        "Recall":    round(recall_score(y_true_upload, preds, zero_division=0), 4),
                        "F1 Score":  round(f1_score(y_true_upload, preds, zero_division=0), 4),
                        "MCC":       round(matthews_corrcoef(y_true_upload, preds), 4),
                    }

                    st.markdown("#### Evaluation on Uploaded Data")
                    mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
                    mc1.metric("Accuracy",  f"{upload_metrics['Accuracy']:.4f}")
                    mc2.metric("AUC",       f"{upload_metrics['AUC']:.4f}" if upload_metrics["AUC"] else "N/A")
                    mc3.metric("Precision",  f"{upload_metrics['Precision']:.4f}")
                    mc4.metric("Recall",     f"{upload_metrics['Recall']:.4f}")
                    mc5.metric("F1 Score",   f"{upload_metrics['F1 Score']:.4f}")
                    mc6.metric("MCC",        f"{upload_metrics['MCC']:.4f}")

                    cm_upload = confusion_matrix(y_true_upload, preds)
                    st.markdown("#### Confusion Matrix (Uploaded Data)")
                    st.pyplot(plot_confusion_matrix(cm_upload, target_names))

        except Exception as e:
            st.error(f"Error processing file: {e}")
    else:
        st.markdown(
            '<div class="info-box">👈 Upload a CSV file from the sidebar to make '
            "predictions. You can download the sample test CSV first to see the "
            "expected format.</div>",
            unsafe_allow_html=True,
        )


# ── Footer ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#64748b; font-size:0.85rem;'>"
    "ML Assignment 2 — BITS Pilani WILP  ·  M.Tech AIML/DSE"
    "</div>",
    unsafe_allow_html=True,
)
