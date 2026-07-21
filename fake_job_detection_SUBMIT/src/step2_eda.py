"""
STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
========================================
- Dataset shape, dtypes, null values
- Class distribution (fraudulent vs. legitimate)
- Feature-level analysis
- Text length distributions
- Visualizations saved to reports/
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("reports", exist_ok=True)

def load_data(path="data/fake_job_postings.csv"):
    df = pd.read_csv(path)
    print(f"✅ Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df

def basic_info(df):
    print("\n" + "="*60)
    print("BASIC DATASET INFORMATION")
    print("="*60)
    print(f"Shape       : {df.shape}")
    print(f"Columns     : {list(df.columns)}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nMissing Values (%):\n{(df.isnull().mean()*100).round(2)}")

def class_distribution(df):
    print("\n" + "="*60)
    print("CLASS DISTRIBUTION")
    print("="*60)
    counts = df["fraudulent"].value_counts()
    pct = df["fraudulent"].value_counts(normalize=True) * 100
    print(f"Legitimate (0) : {counts[0]:>6}  ({pct[0]:.1f}%)")
    print(f"Fraudulent (1) : {counts[1]:>6}  ({pct[1]:.1f}%)")
    print(f"Imbalance Ratio: {counts[0]/counts[1]:.1f}:1")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(["Legitimate", "Fraudulent"], [counts[0], counts[1]],
                color=["#2ecc71", "#e74c3c"], edgecolor="black")
    axes[0].set_title("Class Distribution (Count)", fontsize=14)
    axes[0].set_ylabel("Count")
    for i, v in enumerate([counts[0], counts[1]]):
        axes[0].text(i, v + 50, str(v), ha="center", fontweight="bold")

    axes[1].pie([counts[0], counts[1]], labels=["Legitimate", "Fraudulent"],
                colors=["#2ecc71", "#e74c3c"], autopct="%1.1f%%", startangle=90)
    axes[1].set_title("Class Distribution (%)", fontsize=14)

    plt.tight_layout()
    plt.savefig("reports/01_class_distribution.png", dpi=150)
    plt.close()
    print("📊 Saved: reports/01_class_distribution.png")

def missing_value_heatmap(df):
    fig, ax = plt.subplots(figsize=(12, 5))
    miss = (df.isnull().mean() * 100).sort_values(ascending=False)
    miss = miss[miss > 0]
    if len(miss) > 0:
        bars = ax.barh(miss.index, miss.values, color="#e67e22")
        ax.set_xlabel("Missing Values (%)")
        ax.set_title("Missing Value Percentage by Feature", fontsize=14)
        for bar, val in zip(bars, miss.values):
            ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                    f"{val:.1f}%", va="center")
    else:
        ax.text(0.5, 0.5, "No Missing Values!", transform=ax.transAxes,
                ha="center", va="center", fontsize=16)
    plt.tight_layout()
    plt.savefig("reports/02_missing_values.png", dpi=150)
    plt.close()
    print("📊 Saved: reports/02_missing_values.png")

def text_length_analysis(df):
    text_cols = ["description", "requirements", "company_profile", "benefits"]
    existing = [c for c in text_cols if c in df.columns]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, col in enumerate(existing):
        df_temp = df.copy()
        df_temp[col] = df_temp[col].fillna("")
        df_temp["len"] = df_temp[col].str.len()

        for label, color in [(0, "#2ecc71"), (1, "#e74c3c")]:
            subset = df_temp[df_temp["fraudulent"] == label]["len"]
            axes[i].hist(subset, bins=40, alpha=0.6, color=color,
                         label="Legitimate" if label == 0 else "Fraudulent")

        axes[i].set_title(f"Text Length: {col}", fontsize=12)
        axes[i].set_xlabel("Character Count")
        axes[i].set_ylabel("Frequency")
        axes[i].legend()

    for j in range(len(existing), 4):
        axes[j].set_visible(False)

    plt.suptitle("Text Length Distributions by Class", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig("reports/03_text_length_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("📊 Saved: reports/03_text_length_distributions.png")

def binary_feature_analysis(df):
    binary_cols = [c for c in ["telecommuting", "has_company_logo", "has_questions"] if c in df.columns]
    if not binary_cols:
        return

    fig, axes = plt.subplots(1, len(binary_cols), figsize=(14, 5))
    if len(binary_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, binary_cols):
        ct = pd.crosstab(df[col], df["fraudulent"], normalize="index") * 100
        ct.plot(kind="bar", ax=ax, color=["#2ecc71", "#e74c3c"],
                edgecolor="black", width=0.7)
        ax.set_title(f"{col} vs Fraud Rate", fontsize=11)
        ax.set_xlabel(col)
        ax.set_ylabel("Percentage (%)")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        ax.legend(["Legitimate", "Fraudulent"])

    plt.tight_layout()
    plt.savefig("reports/04_binary_features.png", dpi=150)
    plt.close()
    print("📊 Saved: reports/04_binary_features.png")

def categorical_analysis(df):
    cat_cols = [c for c in ["employment_type", "required_experience", "required_education", "industry"] if c in df.columns]

    for col in cat_cols:
        fraud_rate = df.groupby(col)["fraudulent"].mean().sort_values(ascending=False).head(10)
        fig, ax = plt.subplots(figsize=(12, 5))
        bars = ax.bar(range(len(fraud_rate)), fraud_rate.values * 100,
                      color="#e74c3c", edgecolor="black", alpha=0.8)
        ax.set_xticks(range(len(fraud_rate)))
        ax.set_xticklabels(fraud_rate.index, rotation=45, ha="right")
        ax.set_title(f"Fraud Rate by {col} (Top 10)", fontsize=13)
        ax.set_ylabel("Fraud Rate (%)")
        for bar, val in zip(bars, fraud_rate.values):
            ax.text(bar.get_x() + bar.get_width()/2, val*100 + 0.3,
                    f"{val*100:.1f}%", ha="center", fontsize=9)
        plt.tight_layout()
        fname = f"reports/05_fraud_rate_{col}.png"
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"📊 Saved: {fname}")

def run_eda():
    print("=" * 60)
    print("STEP 2: EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    df = load_data()
    basic_info(df)
    class_distribution(df)
    missing_value_heatmap(df)
    text_length_analysis(df)
    binary_feature_analysis(df)
    categorical_analysis(df)
    print("\n✅ EDA Complete! All charts saved in reports/")
    return df

if __name__ == "__main__":
    run_eda()
