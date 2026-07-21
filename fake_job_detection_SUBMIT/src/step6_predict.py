"""
STEP 6: PREDICTION SYSTEM
==========================
A functional system to classify new/unseen job postings
as Fraudulent or Legitimate.

Usage:
    python src/step6_predict.py
    OR import predict_job() in your own script
"""

import joblib
import re
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from scipy.sparse import hstack, csr_matrix
import numpy as np

# NLTK setup
for r in ["stopwords", "punkt"]:
    nltk.download(r, quiet=True)

STEMMER = PorterStemmer()
try:
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    STOP_WORDS = set()


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    tokens = [STEMMER.stem(t) for t in tokens]
    return " ".join(tokens)


def load_artifacts():
    """Load all saved model artifacts."""
    try:
        vectorizer     = joblib.load("models/tfidf_vectorizer.pkl")
        scaler         = joblib.load("models/scaler.pkl")
        struct_features = joblib.load("models/struct_features.pkl")
        best_name      = joblib.load("models/best_model_name.pkl")
        all_models     = joblib.load("models/all_models.pkl")
        best_model     = all_models[best_name]
        return vectorizer, scaler, struct_features, best_model, best_name
    except FileNotFoundError as e:
        raise RuntimeError(
            f"Model files not found: {e}\n"
            "Please run the full pipeline first (python src/run_pipeline.py)"
        )


def predict_job(job_dict, model=None, vectorizer=None, scaler=None,
                struct_features=None, model_name=None):
    """
    Predict whether a job posting is fraudulent.

    Parameters
    ----------
    job_dict : dict  — keys: title, description, requirements,
                       company_profile, benefits, location,
                       salary_range, telecommuting (0/1),
                       has_company_logo (0/1), has_questions (0/1)

    Returns
    -------
    dict with prediction, confidence, and explanation
    """
    if model is None:
        vectorizer, scaler, struct_features, model, model_name = load_artifacts()

    # --- Text features ---
    text_cols = ["title", "company_profile", "description", "requirements", "benefits"]
    combined = " ".join(str(job_dict.get(c, "")) for c in text_cols)
    cleaned = clean_text(combined)
    X_text = vectorizer.transform([cleaned])

    # --- Structural features ---
    struct_vals = []
    for feat in struct_features:
        if feat == "has_salary":
            val = 1 if str(job_dict.get("salary_range", "")).strip() != "" else 0
        elif feat == "has_location":
            val = 1 if str(job_dict.get("location", "")).strip() != "" else 0
        else:
            val = int(job_dict.get(feat, 0))
        struct_vals.append(val)

    X_struct = csr_matrix(np.array(struct_vals).reshape(1, -1))
    X_combined = hstack([X_text, X_struct])

    # Scale if Naive Bayes
    if model_name == "Naive Bayes":
        X_combined = scaler.transform(X_combined)

    # Predict
    pred = model.predict(X_combined)[0]

    # Confidence score
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_combined)[0]
        confidence = proba[pred] * 100
    elif hasattr(model, "decision_function"):
        score = model.decision_function(X_combined)[0]
        confidence = min(abs(score) * 20, 99.0)  # heuristic scaling
    else:
        confidence = None

    # Build explanation
    label = "🚨 FRAUDULENT" if pred == 1 else "✅ LEGITIMATE"
    explanation = generate_explanation(job_dict, pred)

    return {
        "prediction": int(pred),
        "label": label,
        "confidence": f"{confidence:.1f}%" if confidence else "N/A",
        "model_used": model_name,
        "explanation": explanation,
    }


def generate_explanation(job_dict, pred):
    """Simple rule-based explanation of red flags."""
    flags = []
    desc = str(job_dict.get("description", "")).lower()
    title = str(job_dict.get("title", "")).lower()

    # Red flags
    suspicious_phrases = [
        "earn $", "work from home", "no experience needed", "guaranteed income",
        "limited spots", "apply now", "instant approval", "processing fee",
        "registration fee", "make money", "earn thousands", "per week"
    ]
    for phrase in suspicious_phrases:
        if phrase in desc or phrase in title:
            flags.append(f"Suspicious phrase detected: '{phrase}'")

    if not job_dict.get("company_profile", "").strip():
        flags.append("No company profile provided")
    if not job_dict.get("salary_range", "").strip():
        flags.append("No salary range specified")
    if not job_dict.get("location", "").strip():
        flags.append("No location specified")
    if not job_dict.get("requirements", "").strip():
        flags.append("No requirements listed")
    if int(job_dict.get("has_company_logo", 0)) == 0:
        flags.append("No company logo")

    if pred == 1:
        return "Red flags found:\n" + ("\n".join(f"  • {f}" for f in flags) if flags
               else "  • Model detected fraudulent patterns in text")
    else:
        return "No major red flags detected. Posting appears legitimate."


def interactive_demo():
    """Run an interactive prediction demo."""
    print("\n" + "="*60)
    print("STEP 6: FAKE JOB PREDICTION SYSTEM")
    print("="*60)

    vectorizer, scaler, struct_features, model, model_name = load_artifacts()
    print(f"✅ Model loaded: {model_name}\n")

    # --- Test Case 1: Fraudulent ---
    print("─"*60)
    print("TEST CASE 1: Suspicious Job Posting")
    print("─"*60)
    fake_job = {
        "title": "Work From Home - Earn $5000/Week Easily!",
        "description": ("Make money online from home! No experience needed. "
                        "Earn $5000 per week guaranteed. Limited spots available. "
                        "Registration fee of $50 required. Apply now!"),
        "requirements": "",
        "company_profile": "",
        "benefits": "",
        "location": "",
        "salary_range": "",
        "telecommuting": 1,
        "has_company_logo": 0,
        "has_questions": 0,
    }
    result = predict_job(fake_job, model, vectorizer, scaler, struct_features, model_name)
    print(f"Job Title  : {fake_job['title']}")
    print(f"Prediction : {result['label']}")
    print(f"Confidence : {result['confidence']}")
    print(f"Explanation: {result['explanation']}")

    # --- Test Case 2: Legitimate ---
    print("\n" + "─"*60)
    print("TEST CASE 2: Legitimate Job Posting")
    print("─"*60)
    real_job = {
        "title": "Senior Software Engineer - Python & Cloud",
        "description": ("We are a leading fintech company seeking a Senior Software Engineer "
                        "with 5+ years of experience in Python, AWS, and microservices. "
                        "You will design scalable backend systems and mentor junior engineers."),
        "requirements": ("Bachelor's or Master's in Computer Science. "
                         "5+ years Python. Strong understanding of REST APIs and databases."),
        "company_profile": "TechCorp Inc. — 12 years in financial technology, 500+ employees.",
        "benefits": "Health insurance, 401k, 20 days PTO, remote-friendly.",
        "location": "San Francisco, CA, US",
        "salary_range": "120000-160000",
        "telecommuting": 0,
        "has_company_logo": 1,
        "has_questions": 1,
    }
    result = predict_job(real_job, model, vectorizer, scaler, struct_features, model_name)
    print(f"Job Title  : {real_job['title']}")
    print(f"Prediction : {result['label']}")
    print(f"Confidence : {result['confidence']}")
    print(f"Explanation: {result['explanation']}")

    # --- Test Case 3: Edge case ---
    print("\n" + "─"*60)
    print("TEST CASE 3: Ambiguous Job Posting")
    print("─"*60)
    edge_job = {
        "title": "Marketing Assistant",
        "description": "Join our dynamic team as a Marketing Assistant. Flexible hours.",
        "requirements": "Good communication skills preferred.",
        "company_profile": "",
        "benefits": "Competitive pay.",
        "location": "New York, NY",
        "salary_range": "",
        "telecommuting": 1,
        "has_company_logo": 0,
        "has_questions": 0,
    }
    result = predict_job(edge_job, model, vectorizer, scaler, struct_features, model_name)
    print(f"Job Title  : {edge_job['title']}")
    print(f"Prediction : {result['label']}")
    print(f"Confidence : {result['confidence']}")
    print(f"Explanation: {result['explanation']}")

    print("\n✅ Prediction system demo complete!")
    print("\n⚠️  LIMITATIONS:")
    print("  • Model trained on historical data; new fraud patterns may be missed")
    print("  • Short/vague job descriptions may be misclassified")
    print("  • TF-IDF cannot understand semantic meaning (no context awareness)")
    print("  • Model should be retrained periodically as fraud tactics evolve")


if __name__ == "__main__":
    interactive_demo()
