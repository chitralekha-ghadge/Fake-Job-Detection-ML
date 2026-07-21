# Fake Job Posting Detection
### Internship Final Project — Machine Learning & NLP

## Dataset
Source: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
Download fake_job_postings.csv and place in data/ folder.

## Setup
```bash
pip install -r requirements.txt
python run_pipeline.py
```

## Pipeline Steps
1. step1_download_data.py  — Data acquisition
2. step2_eda.py            — Exploratory Data Analysis
3. step3_preprocessing.py  — Text cleaning, TF-IDF, SMOTE
4. step4_train_models.py   — Train 5 classifiers
5. step5_evaluate.py       — Evaluate & compare models
6. step6_predict.py        — Prediction system demo

## Models
Logistic Regression, Naive Bayes, Decision Tree, Random Forest, Linear SVM

## Techniques
- Text Preprocessing: NLTK stopwords, stemming
- Feature Extraction: TF-IDF (unigrams + bigrams, 5000 features)
- Imbalance Handling: SMOTE
- Evaluation: Accuracy, Precision, Recall, F1-Score, ROC-AUC

## Output
- reports/model_comparison.csv
- reports/06_confusion_matrices.png
- reports/07_metric_comparison.png
- models/*.pkl (saved trained models)
