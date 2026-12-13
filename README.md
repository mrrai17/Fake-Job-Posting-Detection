
# Fake Job Posting Detection

A Machine Learning project that identifies potentially fraudulent job postings using Natural Language Processing (NLP), TF-IDF Vectorization, and Logistic Regression.

The project also includes a rule-based contextual warning system to identify suspicious job-related requests.

## Project Overview

Fake job postings can expose job seekers to financial fraud and identity theft.

This project analyzes job posting information and predicts whether a posting is likely genuine or potentially fraudulent.

It also checks for suspicious patterns such as requests for personal bank transactions, cryptocurrency payments, and upfront fees.

## Features

- Job posting fraud classification.
- Text preprocessing and cleaning.
- TF-IDF text vectorization.
- Logistic Regression classification.
- Fraud probability and genuine probability.
- Contextual risk warnings.
- Flask-based web application.
- Exploratory Data Analysis (EDA).
- Model evaluation and comparison.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- NLTK
- Flask
- Joblib

## Machine Learning Model

**Selected Algorithm:** Logistic Regression

**Text Feature Extraction:** TF-IDF Vectorization

**Classification Threshold:** 0.60

### Model Evaluation

| Metric | Result |
|---|---:|
| Accuracy | 98.29% |
| Precision | 80.43% |
| Recall | 85.55% |
| F1 Score | 82.91% |

These results are from the project's evaluated test split. They should not be interpreted as guaranteed real-world performance.

## Contextual Warning System

The application checks for six suspicious patterns:

1. Personal Account Transaction
2. Payment Before Employment
3. Sensitive Financial Request
4. Crypto Transaction
5. High Pay and Low Hours
6. Company Check Purchase

These warnings are separate from the ML prediction and are supplementary indicators, not proof of fraud.

## Dataset

Dataset: Fake Job Postings Dataset (EMSCAD)

Source: [Kaggle - Real or Fake Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)

- Total records: 17,880
- Genuine postings: 17,014
- Fraudulent postings: 866

Target column:
- `0` = Genuine
- `1` = Fraudulent

## Project Structure

```text
Fake Job Posting Detection/
│
├── dataset/
│   ├── fake_job_postings.csv
│   ├── cleaned_fake_job_postings.csv
│   ├── feature_engineered_jobs.csv
│   └── contextual_features.csv
│
├── models/
│   ├── fake_job_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── threshold.pkl
│
├── templates/
│   └── index.html
│
├── static/
│
├── reports/
│
├── app.py
├── train_model.py
├── preprocessing.py
├── data_analysis.py
├── model_comparison.py
├── model_tuning.py
├── model_inspection.py
├── feature_analysis.py
├── contextual_features.py
├── evaluate_contextual_rules.py
├── analyze_fraud_patterns.py
├── analyze_combined_patterns.py
├── final_model_evaluation.py
├── generate_project_report.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd "Fake Job Posting Detection"
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Flask application

```bash
python app.py
```

### 7. Open in your browser

```text
http://127.0.0.1:5000/
```

## Limitations

- The dataset contains historical job postings from 2012–2014.
- Modern fraud techniques may differ from historical patterns.
- Contextual rules can generate false warnings.
- A genuine prediction does not guarantee that a job is safe.
- Independent validation using newer job postings is needed.

## Future Improvements

- Evaluate the model on newer job posting datasets.
- Improve contextual fraud detection.
- Explore additional NLP techniques.
- Improve model generalization.
- Add more comprehensive testing.

## Disclaimer

This project is developed for educational and research purposes. Its predictions are not a guarantee of job authenticity. Always independently verify employers and job offers before sharing personal or financial information.
