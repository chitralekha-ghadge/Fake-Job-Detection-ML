"""
STEP 5: MODEL EVALUATION & COMPARISON
======================================
- Accuracy, Precision, Recall, F1, ROC-AUC
- Confusion matrices for all models
- Comparative bar charts
- Best model selection with justification
"""

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)

os.makedirs("reports", exist_ok=True)


def evaluate_model(name, model, X_test, y_test, scaler=None):
    X_input = scaler.transform(X_test) if (name == "Naive Bayes" and scaler) else X_test
    y_pred = model.predict(X_input)

    # For ROC-AUC, get probability/decision scores
    try:
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_input)[:, 1]
        else:
            y_score = model.decision_function(X_input)
        auc = roc_auc_score(y_test, y_score)
    except Exception:
        auc = None

    metrics = {
        "Model": name,
        "Accuracy":  round(accuracy_score(y_test, y_pred) * 100, 2),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
        "Recall":    round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
        "F1-Score":  round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
        "ROC-AUC":   round(auc * 100, 2) if auc is not None else "N/A",
    }
    return metrics, y_pred, confusion_matrix(y_test, y_pred)


def plot_confusion_matrices(results):
    models_list = list(results.keys())
    n = len(models_list)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, name in enumerate(models_list):
        cm = results[name]["cm"]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[i],
                    xticklabels=["Legit", "Fake"],
                    yticklabels=["Legit", "Fake"])
        axes[i].set_title(f"{name}", fontsize=12, fontweight="bold")
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("Actual")

    for j in range(len(models_list), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Confusion Matrices — All Models", fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig("reports/06_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("📊 Saved: reports/06_confusion_matrices.png")


def plot_metric_comparison(df_metrics):
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    # Only numeric ROC-AUC rows
    df_plot = df_metrics.copy()
    df_plot = df_plot[df_plot["ROC-AUC"] != "N/A"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6"]

    for i, metric in enumerate(metrics):
        vals = df_metrics.set_index("Model")[metric]
        bars = axes[i].bar(vals.index, vals.values, color=colors, edgecolor="black", alpha=0.85)
        axes[i].set_title(f"{metric} Comparison", fontsize=13, fontweight="bold")
        axes[i].set_ylabel(f"{metric} (%)")
        axes[i].set_ylim(0, 110)
        axes[i].tick_params(axis="x", rotation=20)
        for bar, val in zip(bars, vals.values):
            axes[i].text(bar.get_x() + bar.get_width()/2, val + 1,
                         f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")

    plt.suptitle("Model Performance Comparison", fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig("reports/07_metric_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("📊 Saved: reports/07_metric_comparison.png")


def plot_summary_heatmap(df_metrics):
    df_heat = df_metrics.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-Score"]].astype(float)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(df_heat, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax,
                linewidths=0.5, linecolor="gray", cbar_kws={"label": "Score (%)"})
    ax.set_title("Model Performance Summary Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/08_summary_heatmap.png", dpi=150)
    plt.close()
    print("📊 Saved: reports/08_summary_heatmap.png")


def print_classification_reports(results, y_test):
    print("\n" + "="*60)
    print("DETAILED CLASSIFICATION REPORTS")
    print("="*60)
    for name, res in results.items():
        print(f"\n📋 {name}:")
        print(classification_report(y_test, res["y_pred"],
                                    target_names=["Legitimate", "Fraudulent"]))


def select_best_model(df_metrics):
    print("\n" + "="*60)
    print("BEST MODEL SELECTION")
    print("="*60)
    # Priority: F1-Score (best for imbalanced classes)
    best_row = df_metrics.loc[df_metrics["F1-Score"].idxmax()]
    best_name = best_row["Model"]
    print(f"\n🏆 Best Model: {best_name}")
    print(f"   F1-Score  : {best_row['F1-Score']}%")
    print(f"   Recall    : {best_row['Recall']}%")
    print(f"   Precision : {best_row['Precision']}%")
    print(f"   Accuracy  : {best_row['Accuracy']}%")
    print("\n💡 Justification:")
    print("   For fraud detection, F1-Score is the best metric because:")
    print("   - The dataset is imbalanced (more legit than fake)")
    print("   - Recall matters: missing a fraud (False Negative) is costly")
    print("   - Precision matters: flagging real jobs is also bad")
    print("   - F1 balances both Precision and Recall")
    return best_name


def run_evaluation():
    print("\n" + "="*60)
    print("STEP 5: MODEL EVALUATION & COMPARISON")
    print("="*60)

    data = joblib.load("models/processed_data.pkl")
    X_test = data["X_test"]
    y_test = data["y_test"]
    all_models = joblib.load("models/all_models.pkl")
    scaler = joblib.load("models/scaler.pkl")

    metrics_list = []
    results = {}

    for name, model in all_models.items():
        print(f"📊 Evaluating: {name} ...", end=" ")
        m, y_pred, cm = evaluate_model(name, model, X_test, y_test, scaler)
        metrics_list.append(m)
        results[name] = {"y_pred": y_pred, "cm": cm}
        print(f"F1={m['F1-Score']}%  Recall={m['Recall']}%")

    df_metrics = pd.DataFrame(metrics_list)
    print("\n" + "="*60)
    print("RESULTS SUMMARY TABLE")
    print("="*60)
    print(df_metrics.to_string(index=False))

    # Save CSV report
    df_metrics.to_csv("reports/model_comparison.csv", index=False)
    print("\n📄 Saved: reports/model_comparison.csv")

    # Plots
    plot_confusion_matrices(results)
    plot_metric_comparison(df_metrics)
    plot_summary_heatmap(df_metrics)
    print_classification_reports(results, y_test)
    best = select_best_model(df_metrics)

    # Save best model name
    joblib.dump(best, "models/best_model_name.pkl")
    print(f"\n✅ Evaluation complete. Best model: {best}")
    return df_metrics, best


if __name__ == "__main__":
    run_evaluation()
