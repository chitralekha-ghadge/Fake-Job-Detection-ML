"""
STEP 1: DATA ACQUISITION
========================
Dataset: Real or Fake Job Posting Prediction
Source: Kaggle - shivamb/real-or-fake-fake-jobposting-prediction
"""

import os
import sys

def download_via_kaggle_api():
    """Download dataset using Kaggle API (requires kaggle.json credentials)."""
    try:
        import kaggle
        print("Downloading dataset from Kaggle...")
        os.makedirs("data", exist_ok=True)
        kaggle.api.dataset_download_files(
            "shivamb/real-or-fake-fake-jobposting-prediction",
            path="data/",
            unzip=True
        )
        print("✅ Dataset downloaded successfully to data/")
        return True
    except Exception as e:
        print(f"Kaggle API failed: {e}")
        return False


def download_via_direct_url():
    """Download using requests (alternative method)."""
    try:
        import urllib.request
        url = "https://raw.githubusercontent.com/dsrscientist/dataset1/master/fake_job_postings.csv"
        os.makedirs("data", exist_ok=True)
        print("Attempting direct download...")
        urllib.request.urlretrieve(url, "data/fake_job_postings.csv")
        print("✅ Dataset downloaded via direct URL.")
        return True
    except Exception as e:
        print(f"Direct download failed: {e}")
        return False


def create_sample_dataset():
    """
    Creates a minimal sample dataset for testing when internet access is unavailable.
    For the real project, replace data/fake_job_postings.csv with the actual Kaggle dataset.
    """
    import pandas as pd
    import numpy as np

    print("⚠️  Creating sample dataset for demonstration...")
    print("For real results, download from: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction")

    np.random.seed(42)
    n = 500

    real_descriptions = [
        "We are looking for a skilled software engineer with 3+ years of experience in Python and cloud technologies.",
        "Join our dynamic marketing team as a content strategist. Must have excellent communication skills.",
        "Seeking experienced data analyst proficient in SQL, Excel, and data visualization tools.",
        "Customer service representative needed for our growing e-commerce company. Full benefits included.",
        "Financial analyst role at a Fortune 500 company. CFA preferred. Competitive salary package.",
    ]
    fake_descriptions = [
        "Work from home and earn $5000 per week! No experience needed. Apply now for instant approval.",
        "Make money online easily. Just $50 registration fee and start earning immediately!",
        "Exciting opportunity!!! Earn thousands weekly from home. No skills required. Limited spots!!!",
        "Be your own boss. Guaranteed income. Send resume and $99 processing fee to get started.",
        "Urgently hiring! Get paid $200/hour to like Facebook posts. No experience required!!!",
    ]

    records = []
    for i in range(n):
        is_fake = 1 if i < int(n * 0.17) else 0
        desc_pool = fake_descriptions if is_fake else real_descriptions
        desc = desc_pool[i % len(desc_pool)]

        records.append({
            "job_id": i + 1,
            "title": "Software Engineer" if not is_fake else "Work From Home - Earn Big",
            "location": "New York, NY, US" if not is_fake else "",
            "department": "Engineering" if not is_fake else "",
            "salary_range": "80000-120000" if not is_fake else "",
            "company_profile": "Leading tech company with 10+ years of excellence." if not is_fake else "",
            "description": desc,
            "requirements": "Bachelor's degree in CS. 3+ years experience." if not is_fake else "",
            "benefits": "Health insurance, 401k, paid vacation." if not is_fake else "",
            "telecommuting": np.random.randint(0, 2),
            "has_company_logo": 1 if not is_fake else np.random.randint(0, 2),
            "has_questions": np.random.randint(0, 2),
            "employment_type": "Full-time" if not is_fake else "",
            "required_experience": "Mid-Senior level" if not is_fake else "",
            "required_education": "Bachelor's Degree" if not is_fake else "",
            "industry": "Information Technology" if not is_fake else "",
            "function": "Engineering" if not is_fake else "",
            "fraudulent": is_fake,
        })

    df = pd.DataFrame(records)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/fake_job_postings.csv", index=False)
    print(f"✅ Sample dataset created: {n} records ({int(n*0.17)} fake, {n - int(n*0.17)} real)")
    return True


if __name__ == "__main__":
    print("=" * 60)
    print("STEP 1: DATA ACQUISITION")
    print("=" * 60)

    # Check if dataset already exists
    if os.path.exists("data/fake_job_postings.csv"):
        print("✅ Dataset already exists at data/fake_job_postings.csv")
        sys.exit(0)

    # Try methods in order
    if not download_via_kaggle_api():
        if not download_via_direct_url():
            create_sample_dataset()

    print("\n📋 INSTRUCTIONS FOR FULL DATASET:")
    print("1. Go to: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction")
    print("2. Download 'fake_job_postings.csv'")
    print("3. Place it in the 'data/' folder")
    print("4. Then run the remaining pipeline steps")
