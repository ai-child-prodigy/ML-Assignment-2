"""
ML Assignment 2 - Classification Model Training Script
=======================================================
Dataset: Breast Cancer Wisconsin (Diagnostic) - UCI ML Repository
Models:  Logistic Regression, Decision Tree, KNN, Naive Bayes,
         Random Forest, XGBoost
Metrics: Accuracy, AUC, Precision, Recall, F1 Score, MCC
"""

import numpy as np
import pandas as pd
import json
import os
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ── Classification Models ──────────────────────────────────────────────
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# ── Evaluation Metrics ─────────────────────────────────────────────────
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
#  DATA LOADING & PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════

def load_data():
    """Load the Breast Cancer Wisconsin (Diagnostic) dataset."""
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")
    return X, y, data


def split_and_scale(X, y, test_size=0.2, random_state=42):
    """Split into train/test sets and standardise features."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X.columns, index=X_test.index
    )
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


# ═══════════════════════════════════════════════════════════════════════
#  MODEL DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════

def get_models():
    """Return an ordered dict of model_name → untrained model instance."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=10000, random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes (Gaussian)": GaussianNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        ),
    }


# ═══════════════════════════════════════════════════════════════════════
#  EVALUATION
# ═══════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_pred, y_prob=None):
    """Compute the 6 required evaluation metrics."""
    return {
        "Accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "AUC":       round(roc_auc_score(y_true, y_prob), 4) if y_prob is not None else None,
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "F1 Score":  round(f1_score(y_true, y_pred, zero_division=0), 4),
        "MCC":       round(matthews_corrcoef(y_true, y_pred), 4),
    }


def train_and_evaluate(models, X_train, X_test, y_train, y_test):
    """Train every model and collect metrics + artefacts."""
    results = {}
    trained_models = {}

    for name, model in models.items():
        print(f"  Training {name} …")
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = (
            model.predict_proba(X_test)[:, 1]
            if hasattr(model, "predict_proba")
            else None
        )

        metrics = compute_metrics(y_test, y_pred, y_prob)
        cm = confusion_matrix(y_test, y_pred).tolist()
        report = classification_report(y_test, y_pred, output_dict=True)

        results[name] = {
            "metrics": metrics,
            "confusion_matrix": cm,
            "classification_report": report,
        }
        trained_models[name] = model

    return results, trained_models


# ═══════════════════════════════════════════════════════════════════════
#  SAVE ARTEFACTS
# ═══════════════════════════════════════════════════════════════════════

def save_artifacts(results, trained_models, scaler, X_test, y_test, save_dir="model"):
    """Persist models, scaler, metrics JSON, and a sample test CSV."""
    os.makedirs(save_dir, exist_ok=True)

    # Metrics JSON
    with open(os.path.join(save_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"  ✓ metrics.json")

    # Trained models
    for name, model in trained_models.items():
        fname = name.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".pkl"
        joblib.dump(model, os.path.join(save_dir, fname))
        print(f"  ✓ {fname}")

    # Scaler
    joblib.dump(scaler, os.path.join(save_dir, "scaler.pkl"))
    print(f"  ✓ scaler.pkl")

    # Test data (for users to download → re-upload in the Streamlit app)
    test_df = X_test.copy()
    test_df["target"] = y_test.values
    test_df.to_csv(os.path.join(save_dir, "test_data.csv"), index=False)
    print(f"  ✓ test_data.csv")


# ═══════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  ML Assignment 2 — Model Training Pipeline")
    print("=" * 60)

    # 1. Load data
    print("\n[1/4] Loading Breast Cancer Wisconsin dataset …")
    X, y, data = load_data()
    print(f"       Features : {X.shape[1]}")
    print(f"       Instances: {X.shape[0]}")
    print(f"       Classes  : {list(data.target_names)}")

    # 2. Split & scale
    print("\n[2/4] Splitting (80/20) and scaling …")
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)
    print(f"       Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

    # 3. Train & evaluate
    print("\n[3/4] Training models …")
    models = get_models()
    results, trained_models = train_and_evaluate(
        models, X_train, X_test, y_train, y_test
    )

    # 4. Print comparison table
    print("\n" + "=" * 60)
    print("  MODEL COMPARISON TABLE")
    print("=" * 60)
    header = f"{'Model':<26} {'Acc':>7} {'AUC':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'MCC':>7}"
    print(header)
    print("-" * len(header))
    for name, res in results.items():
        m = res["metrics"]
        print(
            f"{name:<26} {m['Accuracy']:>7.4f} {m['AUC']:>7.4f} "
            f"{m['Precision']:>7.4f} {m['Recall']:>7.4f} {m['F1 Score']:>7.4f} {m['MCC']:>7.4f}"
        )

    # 5. Save
    print("\n[4/4] Saving artefacts …")
    save_artifacts(results, trained_models, scaler, X_test, y_test)

    print("\n✅ All done!")
