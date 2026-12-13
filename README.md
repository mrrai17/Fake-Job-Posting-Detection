# Fake Job Posting Detection

A machine learning-based web application that identifies potentially fraudulent job postings using **Natural Language Processing (NLP), TF-IDF Vectorization, and Logistic Regression**.

The project also incorporates a rule-based contextual warning system to highlight suspicious job-related requests and help users make more informed decisions.

---

## Project Overview

Online job fraud is a growing concern for job seekers. Fraudulent recruiters may use fake job listings to collect personal information, request advance payments, or misuse financial accounts.

This project analyzes job posting details and predicts whether a listing is likely genuine or potentially fraudulent. It combines machine learning predictions with supplementary contextual risk warnings.

## Key Features

- **Fraud Classification:** Predicts whether a job posting is likely genuine or potentially fraudulent.
- **NLP-Based Text Processing:** Processes job descriptions and related textual information.
- **TF-IDF Vectorization:** Converts job posting text into numerical features.
- **Logistic Regression:** Classifies job postings using a trained machine learning model.
- **Probability Scores:** Displays genuine and fraudulent prediction probabilities.
- **Contextual Risk Warnings:** Identifies six suspicious patterns through rule-based checks.
- **Web Interface:** Provides an interactive application built using Flask.
- **Exploratory Data Analysis:** Analyzes job posting patterns and fraudulent listings.

## Application Screenshots

The following screenshots show the application's interface and example outputs.

### Screenshot 1
![Application Screenshot 1](Images/Screenshot%202026-12-13%20190345.png)

### Screenshot 2
![Application Screenshot 2](Images/Screenshot%202026-12-13%20190355.png)

### Screenshot 3
![Application Screenshot 3](Images/Screenshot%202026-12-13%20190602.png)

### Screenshot 4
![Application Screenshot 4](Images/Screenshot%202026-12-13%20190616.png)

### Screenshot 5
![Application Screenshot 5](Images/Screenshot%202026-12-13%20190645.png)

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning and model evaluation |
| NLTK | Natural Language Processing |
| Flask | Web application development |
| Joblib | Saving and loading trained models |

## Machine Learning Approach

**Selected Algorithm:** Logistic Regression

**Feature Extraction:** TF-IDF Vectorization

**Classification Threshold:** 0.60

The model uses job title, company profile, description, requirements, and benefits as textual inputs.

### Model Performance

The following results were obtained during the project's evaluated test split.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 98.29% |
| Precision | 80.43% |
| Recall | 85.55% |
| F1 Score | 82.91% |

These metrics describe performance on the evaluated dataset split and do not guarantee equivalent performance on new or real-world job postings.

## Contextual Warning System

In addition to machine learning predictions, the application checks for six suspicious patterns:

1. Personal Account Transaction
2. Payment Before Employment
3. Sensitive Financial Request
4. Crypto Transaction
5. High Pay and Low Hours
6. Company Check Purchase

**Note:** Contextual warnings are separate from the machine learning prediction. They are supplementary risk indicators and should not be treated as proof of fraud.

## Dataset

**Dataset:** Fake Job Postings Dataset (EMSCAD)

**Source:** [Kaggle – Real or Fake Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)

| Dataset Information | Count |
|---|---:|
| Total Job Postings | 17,880 |
| Genuine Postings | 17,014 |
| Fraudulent Postings | 866 |

**Target Variable:**
- `0` – Genuine
- `1` – Fraudulent

The dataset contains historical job postings from 2012–2014.

## Project Structure

```text
Fake Job Posting Detection/
│
├── dataset/
│   ├── fake_job_postings.csv
│   └── cleaned_fake_job_postings.csv
│
├── Images/
│   ├── Screenshot 2026-12-13 190345.png
│   ├── Screenshot 2026-12-13 190355.png
│   ├── Screenshot 2026-12-13 190602.png
│   ├── Screenshot 2026-12-13 190616.png
│   └── Screenshot 2026-12-13 190645.png
│
├── models/
│   ├── fake_job_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── threshold.pkl
│
├── templates/
│   └── index.html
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

Some large generated datasets are excluded from GitHub through `.gitignore` but remain available in the local project.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/mrrai17/Fake-Job-Posting-Detection.git
```

### 2. Navigate to the project directory

```bash
cd Fake-Job-Posting-Detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

For Windows PowerShell:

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

### 7. Open the application

Visit the following address in your browser:

```text
http://127.0.0.1:5000/
```

## Limitations

- The dataset contains historical job postings from 2012–2014.
- Modern fraud techniques may differ from patterns in the training data.
- Contextual rules may generate false warnings.
- A genuine prediction does not guarantee that a job is safe.
- Further validation using newer job posting datasets is required.

## Future Improvements

- Evaluate the model using more recent job posting datasets.
- Improve contextual fraud detection.
- Explore advanced NLP techniques.
- Improve model generalization.
- Add more comprehensive testing.

## Disclaimer

This project is developed for educational and research purposes. Its predictions are not a guarantee of job authenticity. Always independently verify employers and job offers before sharing personal or financial information.

---

**Developed by Udit Kumar Rai**

[GitHub](https://github.com/mrrai17) | [LinkedIn](https://www.linkedin.com/in/mrrai1709)