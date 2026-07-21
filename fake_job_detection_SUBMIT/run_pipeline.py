"""
run_pipeline.py — Main entry point
====================================
Runs all 6 steps of the Fake Job Detection pipeline in sequence.

Usage:
    python run_pipeline.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


def banner(title):
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)


def main():
    banner("FAKE JOB POSTING DETECTION — FULL PIPELINE")
    print("Internship Final Project | ML & NLP")
    print("Dataset: Real or Fake Job Postings (Kaggle - shivamb)\n")

    total_start = time.time()

    # STEP 1
    banner("STEP 1/6 — DATA ACQUISITION")
    from step1_download_data import download_via_kaggle_api, download_via_direct_url, create_sample_dataset
    if not os.path.exists("data/fake_job_postings.csv"):
        if not download_via_kaggle_api():
            if not download_via_direct_url():
                create_sample_dataset()
    else:
        print("Dataset already present at data/fake_job_postings.csv")

    # STEP 2
    banner("STEP 2/6 — EXPLORATORY DATA ANALYSIS")
    from step2_eda import run_eda
    run_eda()

    # STEP 3
    banner("STEP 3/6 — PREPROCESSING & FEATURE ENGINEERING")
    from step3_preprocessing import preprocess_pipeline
    preprocess_pipeline()

    # STEP 4
    banner("STEP 4/6 — MODEL TRAINING")
    from step4_train_models import train_all_models
    train_all_models()

    # STEP 5
    banner("STEP 5/6 — EVALUATION & COMPARISON")
    from step5_evaluate import run_evaluation
    df_metrics, best_model = run_evaluation()

    # STEP 6
    banner("STEP 6/6 — PREDICTION SYSTEM DEMO")
    from step6_predict import interactive_demo
    interactive_demo()

    elapsed = time.time() - total_start
    banner("PIPELINE COMPLETE")
    print(f"Total time  : {elapsed:.1f} seconds")
    print(f"Best Model  : {best_model}")
    print("\nOutput Files:")
    print("  data/              - Dataset")
    print("  models/            - Trained model .pkl files")
    print("  reports/           - Charts and CSV summary")
    print("\nKey Reports:")
    print("  reports/model_comparison.csv")
    print("  reports/07_metric_comparison.png")
    print("  reports/06_confusion_matrices.png")
    print("  reports/08_summary_heatmap.png")


if __name__ == "__main__":
    main()
