
import os
import pandas as pd
import joblib

# --------------------------------------------------
# 1. Create reports folder
# --------------------------------------------------

os.makedirs("reports", exist_ok=True)

# --------------------------------------------------
# 2. Load project data
# --------------------------------------------------

df = pd.read_csv("dataset/cleaned_fake_job_postings.csv")

comparison = pd.read_csv(
    "reports/final_model_comparison.csv",
    index_col=0
)

threshold = joblib.load("models/threshold.pkl")

total_jobs = len(df)
genuine_jobs = int((df["fraudulent"] == 0).sum())
fraudulent_jobs = int((df["fraudulent"] == 1).sum())

fraud_percentage = round(
    (fraudulent_jobs / total_jobs) * 100, 2
)

# --------------------------------------------------
# 3. Calculate ML evaluation metrics
# --------------------------------------------------

actual = comparison["Actual"]
predicted = comparison["ML_Prediction"]

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

accuracy = accuracy_score(actual, predicted)
precision = precision_score(actual, predicted, zero_division=0)
recall = recall_score(actual, predicted, zero_division=0)
f1 = f1_score(actual, predicted, zero_division=0)

tn, fp, fn, tp = confusion_matrix(
    actual, predicted, labels=[0, 1]
).ravel()

# --------------------------------------------------
# 4. Project report content
# --------------------------------------------------

report = f"""
# Fake Job Posting Detection

## 1. Project Overview

Fake Job Posting Detection is a machine learning project
designed to identify potentially fraudulent job postings.

The project uses Natural Language Processing (NLP) and
TF-IDF vectorization with Logistic Regression to classify
job postings as genuine or fraudulent.

A separate contextual warning system checks suspicious
phrases and requests that may indicate job scams.

## 2. Project Objectives

- Analyze job posting data.
- Identify patterns associated with fraudulent postings.
- Clean and preprocess textual data.
- Train and evaluate machine learning models.
- Detect potentially fraudulent job postings.
- Provide contextual warnings for suspicious job-related requests.
- Develop a web application using Flask.

## 3. Dataset Information

Dataset: Fake Job Postings Dataset (EMSCAD)

Total job postings: {total_jobs}

Genuine job postings: {genuine_jobs}

Fraudulent job postings: {fraudulent_jobs}

Fraudulent percentage: {fraud_percentage}%

Target column: fraudulent

- 0 = Genuine job posting
- 1 = Fraudulent job posting

The dataset contains job-related information such as
title, location, company profile, description, requirements,
benefits, employment type, industry and function.

## 4. Data Preprocessing

The following preprocessing operations were performed:

- Duplicate records were removed.
- Extra spaces were stripped from text columns.
- Empty strings were converted into missing values.
- Missing text values were replaced with "Not Specified".
- Job-related text columns were combined for model training.

Cleaned dataset:
dataset/cleaned_fake_job_postings.csv

## 5. Exploratory Data Analysis

The following analysis was performed:

1. Genuine versus fraudulent job postings.
2. Fraudulent job percentage.
3. Missing values.
4. Fraud by company logo.
5. Fraud by employment type.
6. Fraud by required experience.
7. Fraud by education.
8. Fraud by industry.
9. Fraud by job function.
10. Fraud by telecommuting.

## 6. Machine Learning

Text representation:
TF-IDF Vectorization

Selected model:
Logistic Regression

Model configuration:
- Maximum iterations: 1000
- Class weight: balanced
- Random state: 42

Classification threshold: {threshold}

## 7. Model Evaluation

Evaluation was performed on a held-out test split.

Accuracy: {accuracy * 100:.2f}%

Precision: {precision * 100:.2f}%

Recall: {recall * 100:.2f}%

F1 Score: {f1 * 100:.2f}%

### Confusion Matrix

| | Predicted Genuine | Predicted Fraudulent |
|---|---:|---:|
| Actual Genuine | {tn} | {fp} |
| Actual Fraudulent | {fn} | {tp} |

## 8. Contextual Warning System

A separate rule-based system checks for suspicious patterns:

- Personal account transactions.
- Payment before employment.
- Sensitive financial information requests.
- Cryptocurrency transactions.
- High pay with low working hours.
- Company check purchases.

These warnings are displayed separately from the machine
learning prediction.

The contextual rules are supplementary warnings and
are not a standalone fraud detection system.

## 9. Web Application

The project uses Flask to provide a web interface.

Users can enter job posting information and receive:

- Machine learning prediction.
- Genuine and fraudulent model scores.
- Contextual warnings for suspicious patterns.

The application runs locally at:

http://127.0.0.1:5000/

## 10. Final Model Evaluation

The saved model evaluation produced:

- Accuracy: {accuracy * 100:.2f}%
- Precision: {precision * 100:.2f}%
- Recall: {recall * 100:.2f}%
- F1 Score: {f1 * 100:.2f}%

The ML model performed better than the contextual rules
on the evaluated test split.

## 11. Limitations

- The dataset contains historical job postings from 2012–2014.
- Modern job scams may use different techniques and language.
- The model may not recognize every new fraud pattern.
- Contextual rules can generate false warnings.
- Model scores should not be treated as proof that a job is genuine.
- Independent validation on newer job postings is still required.

## 12. Conclusion

The project demonstrates how Natural Language Processing
and machine learning can help identify potentially fraudulent
job postings.

Logistic Regression with TF-IDF was selected as the primary
classification model. A separate contextual warning system
provides additional information about suspicious job-related
requests.

The system is intended as a decision-support tool and should
not replace independent verification of employers and job offers.

---

**Project:** Fake Job Posting Detection

**Technology:** Python, Pandas, NumPy, Scikit-learn,
TF-IDF, Logistic Regression, Flask
"""

# --------------------------------------------------
# 5. Save report
# --------------------------------------------------

report_path = "reports/Fake_Job_Posting_Detection_Report.md"

with open(report_path, "w", encoding="utf-8") as file:
    file.write(report)

print("\nProject report generated successfully!")
print("Report location:", report_path)
print("\nDataset records:", total_jobs)
print("ML accuracy:", round(accuracy * 100, 2), "%")
print("ML precision:", round(precision * 100, 2), "%")
print("ML recall:", round(recall * 100, 2), "%")
print("ML F1 score:", round(f1 * 100, 2), "%")
