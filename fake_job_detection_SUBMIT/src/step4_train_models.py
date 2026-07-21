"""
STEP 4: MODEL TRAINING
=======================
Trains 5 classifiers:
  1. Logistic Regression
  2. Naive Bayes (Multinomial)
  3. Decision Tree
  4. Random Forest
  5. Linear SVM
"""

import joblib
import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.preprocessing import MaxAbsScaler

os.makedirs("models", exist_ok=True)


def get_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, random_state=42, class_weight="balanced"
        ),
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=15, min_samples_split=10, random_state=42, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=20, random_state=42,
            class_weight="balanced", n_jobs=-1
        ),
        "Linear SVM": LinearSVC(
            C=1.0, max_iter=2000, random_state=42, class_weight="balanced"
        ),
    }


def train_all_models():
    print("\n" + "="*60)
    print("STEP 4: MODEL TRAINING")
    print("="*60)

    data = joblib.load("models/processed_data.pkl")
    X_train = data["X_train"]
    y_train = data["y_train"]

    # Scale to [0,1] for Naive Bayes (requires non-negative values)
    scaler = MaxAbsScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    joblib.dump(scaler, "models/scaler.pkl")

    models = get_models()
    trained = {}

    for name, model in models.items():
        print(f"\n🔄 Training: {name} ...", end=" ")
        # Naive Bayes needs scaled (non-negative) data
        X_fit = X_train_scaled if name == "Naive Bayes" else X_train
        model.fit(X_fit, y_train)
        trained[name] = model
        joblib.dump(model, f"models/{name.replace(' ', '_').lower()}.pkl")
        print("✅ Done")

    joblib.dump(trained, "models/all_models.pkl")
    print("\n✅ All models trained and saved in models/")
    return trained


if __name__ == "__main__":
    train_all_models()
