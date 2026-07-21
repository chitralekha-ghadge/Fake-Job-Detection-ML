"""
STEP 3: DATA PREPROCESSING & FEATURE ENGINEERING
==================================================
- Fill missing values
- Combine text columns into one feature
- Clean text (lowercase, punctuation, stopwords, stemming)
- TF-IDF vectorization
- Binary/categorical feature encoding
- Handle class imbalance with SMOTE
"""

import pandas as pd
import numpy as np
import re
import os
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE

# Download NLTK resources
def download_nltk():
    resources = ["stopwords", "punkt", "wordnet"]
    for r in resources:
        try:
            nltk.download(r, quiet=True)
        except Exception:
            pass

download_nltk()

os.makedirs("models", exist_ok=True)

STEMMER = PorterStemmer()
try:
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    STOP_WORDS = set()


def load_data(path="data/fake_job_postings.csv"):
    df = pd.read_csv(path)
    print(f"✅ Loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def handle_missing_values(df):
    """Fill NaN in text columns with empty string, binary columns with 0."""
    text_cols = ["title", "location", "department", "company_profile",
                 "description", "requirements", "benefits", "employment_type",
                 "required_experience", "required_education", "industry", "function", "salary_range"]
    binary_cols = ["telecommuting", "has_company_logo", "has_questions"]

    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna("")

    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int)

    missing_pct = (df.isnull().mean() * 100).round(2)
    remaining = missing_pct[missing_pct > 0]
    if len(remaining) == 0:
        print("✅ No missing values remaining.")
    else:
        print(f"⚠️  Remaining missing:\n{remaining}")
    return df


def combine_text_features(df):
    """Concatenate key text fields into a single 'combined_text' column."""
    cols_to_combine = ["title", "company_profile", "description",
                       "requirements", "benefits"]
    existing = [c for c in cols_to_combine if c in df.columns]
    df["combined_text"] = df[existing].apply(
        lambda row: " ".join(row.values.astype(str)), axis=1
    )
    print(f"✅ Combined text features: {existing}")
    return df


def clean_text(text):
    """Clean a single text string."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # Remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)                 # Keep only letters
    text = re.sub(r"\s+", " ", text).strip()               # Normalize spaces
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    tokens = [STEMMER.stem(t) for t in tokens]
    return " ".join(tokens)


def apply_text_cleaning(df):
    print("🔄 Cleaning text (this may take a moment)...")
    df["cleaned_text"] = df["combined_text"].apply(clean_text)
    avg_len_before = df["combined_text"].str.len().mean()
    avg_len_after = df["cleaned_text"].str.len().mean()
    print(f"✅ Avg text length: {avg_len_before:.0f} → {avg_len_after:.0f} chars (after cleaning)")
    return df


def encode_binary_features(df):
    """Use binary/categorical features as numeric input."""
    binary_cols = [c for c in ["telecommuting", "has_company_logo", "has_questions"] if c in df.columns]

    # Has salary range or not
    if "salary_range" in df.columns:
        df["has_salary"] = (df["salary_range"].str.strip() != "").astype(int)

    # Has location or not
    if "location" in df.columns:
        df["has_location"] = (df["location"].str.strip() != "").astype(int)

    struct_features = binary_cols + ["has_salary", "has_location"]
    struct_features = [f for f in struct_features if f in df.columns]
    print(f"✅ Structural features: {struct_features}")
    return df, struct_features


def tfidf_vectorize(df, max_features=5000):
    """Fit TF-IDF vectorizer on training data only."""
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),          # Unigrams + bigrams
        min_df=2,                    # Ignore very rare terms
        max_df=0.95,                 # Ignore very common terms
        sublinear_tf=True            # Apply log normalization
    )
    return vectorizer


def preprocess_pipeline(path="data/fake_job_postings.csv", test_size=0.2, max_features=5000):
    print("\n" + "="*60)
    print("STEP 3: PREPROCESSING PIPELINE")
    print("="*60)

    df = load_data(path)
    df = handle_missing_values(df)
    df = combine_text_features(df)
    df = apply_text_cleaning(df)
    df, struct_features = encode_binary_features(df)

    # Features & labels
    X_text = df["cleaned_text"]
    X_struct = df[struct_features].values
    y = df["fraudulent"].values

    print(f"\n📊 Class counts before SMOTE: {dict(zip(*np.unique(y, return_counts=True)))}")

    # Train/test split (stratified)
    X_text_train, X_text_test, X_struct_train, X_struct_test, y_train, y_test = \
        train_test_split(X_text, X_struct, y,
                         test_size=test_size,
                         random_state=42,
                         stratify=y)

    print(f"Train: {len(y_train)} samples | Test: {len(y_test)} samples")

    # TF-IDF — fit only on training data
    vectorizer = tfidf_vectorize(df, max_features)
    X_tfidf_train = vectorizer.fit_transform(X_text_train)
    X_tfidf_test = vectorizer.transform(X_text_test)

    # Combine TF-IDF + structural features
    from scipy.sparse import hstack, csr_matrix
    X_train_full = hstack([X_tfidf_train, csr_matrix(X_struct_train)])
    X_test_full = hstack([X_tfidf_test, csr_matrix(X_struct_test)])

    print(f"\n🔤 TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"📐 Training matrix shape (text+struct): {X_train_full.shape}")
    print(f"📐 Testing matrix shape  (text+struct): {X_test_full.shape}")

    # Apply SMOTE to training data only
    print("\n🔄 Applying SMOTE to handle class imbalance...")
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_train_res, y_train_res = smote.fit_resample(X_train_full, y_train)
    print(f"✅ After SMOTE: {dict(zip(*np.unique(y_train_res, return_counts=True)))}")

    # Save artifacts
    joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
    joblib.dump(struct_features, "models/struct_features.pkl")
    joblib.dump({
        "X_train": X_train_res,
        "X_test": X_test_full,
        "y_train": y_train_res,
        "y_test": y_test
    }, "models/processed_data.pkl")

    print("\n✅ Preprocessing complete! Saved:")
    print("   - models/tfidf_vectorizer.pkl")
    print("   - models/struct_features.pkl")
    print("   - models/processed_data.pkl")

    return X_train_res, X_test_full, y_train_res, y_test, vectorizer, struct_features


if __name__ == "__main__":
    preprocess_pipeline()
