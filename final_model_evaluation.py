
import pandas as pd
import joblib
import re

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. Load dataset and saved model
# --------------------------------------------------

df = pd.read_csv("dataset/cleaned_fake_job_postings.csv")

model = joblib.load("models/fake_job_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
threshold = joblib.load("models/threshold.pkl")

print("\nFINAL MODEL EVALUATION")
print("=" * 60)

print("Dataset size:", len(df))
print("Saved threshold:", threshold)


# --------------------------------------------------
# 2. Prepare text data
# --------------------------------------------------

text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

df["combined_text"] = (
    df[text_columns]
    .fillna("")
    .astype(str)
    .agg(" ".join, axis=1)
)

X = df["combined_text"]
y = df["fraudulent"]

# Use the same split settings as the original model comparison
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_test_tfidf = vectorizer.transform(X_test)


# --------------------------------------------------
# 3. Evaluate existing ML model
# --------------------------------------------------

probabilities = model.predict_proba(X_test_tfidf)[:, 1]

ml_predictions = (
    probabilities >= threshold
).astype(int)

print("\nML MODEL PERFORMANCE")
print("-" * 60)

print("Accuracy:", round(
    accuracy_score(y_test, ml_predictions), 4
))

print("Precision:", round(
    precision_score(y_test, ml_predictions, zero_division=0), 4
))

print("Recall:", round(
    recall_score(y_test, ml_predictions, zero_division=0), 4
))

print("F1 Score:", round(
    f1_score(y_test, ml_predictions, zero_division=0), 4
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, ml_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    ml_predictions,
    target_names=["Genuine", "Fraudulent"],
    zero_division=0
))


# --------------------------------------------------
# 4. Generate contextual warning flags
# --------------------------------------------------

patterns = {
    "Personal Account Transaction":
        r"personal bank account|personal account|"
        r"receive payments into your account",

    "Payment Before Employment":
        r"registration fee|security deposit|"
        r"application fee|processing fee|"
        r"pay before joining",

    "Sensitive Financial Request":
        r"bank details|bank account number|"
        r"card details|financial information",

    "Crypto Transaction":
        r"cryptocurrency|crypto wallet|"
        r"bitcoin|digital currency",

    "High Pay and Low Hours":
        r"high salary|high pay|earnings per week|"
        r"salary of|per week",

    "Company Check Purchase":
        r"company check|deposit a check|"
        r"cash the check|purchase equipment using a check"
}

test_df = df.loc[X_test.index].copy()

for name, pattern in patterns.items():

    flag_name = name.lower().replace(" ", "_")

    test_df[flag_name] = (
        test_df["combined_text"]
        .str.contains(pattern, case=False, regex=True)
        .astype(int)
    )


# --------------------------------------------------
# 5. Evaluate combined contextual warnings
# --------------------------------------------------

flag_columns = [
    name.lower().replace(" ", "_")
    for name in patterns
]

test_df["contextual_warning"] = (
    test_df[flag_columns].any(axis=1).astype(int)
)

contextual_predictions = test_df["contextual_warning"]
actual = y_test

print("\nCONTEXTUAL RULE PERFORMANCE")
print("-" * 60)

print("Accuracy:", round(
    accuracy_score(actual, contextual_predictions), 4
))

print("Precision:", round(
    precision_score(actual, contextual_predictions, zero_division=0), 4
))

print("Recall:", round(
    recall_score(actual, contextual_predictions, zero_division=0), 4
))

print("F1 Score:", round(
    f1_score(actual, contextual_predictions, zero_division=0), 4
))

print("\nConfusion Matrix:")
print(confusion_matrix(actual, contextual_predictions))


# --------------------------------------------------
# 6. Compare ML and contextual warnings
# --------------------------------------------------

comparison = pd.DataFrame({
    "Actual": actual,
    "ML_Prediction": ml_predictions,
    "Contextual_Warning": contextual_predictions
}, index=X_test.index)

comparison["Both_Detected"] = (
    (comparison["ML_Prediction"] == 1) &
    (comparison["Contextual_Warning"] == 1)
).astype(int)

comparison["ML_Only"] = (
    (comparison["ML_Prediction"] == 1) &
    (comparison["Contextual_Warning"] == 0)
).astype(int)

comparison["Contextual_Only"] = (
    (comparison["ML_Prediction"] == 0) &
    (comparison["Contextual_Warning"] == 1)
).astype(int)

comparison["Neither_Detected"] = (
    (comparison["ML_Prediction"] == 0) &
    (comparison["Contextual_Warning"] == 0)
).astype(int)

print("\nML AND CONTEXTUAL SYSTEM COMPARISON")
print("-" * 60)

print("Both detected:",
      comparison["Both_Detected"].sum())

print("ML only:",
      comparison["ML_Only"].sum())

print("Contextual warning only:",
      comparison["Contextual_Only"].sum())

print("Neither detected:",
      comparison["Neither_Detected"].sum())


# --------------------------------------------------
# 7. Save evaluation reports
# --------------------------------------------------

comparison.to_csv(
    "reports/final_model_comparison.csv",
    index=True
)

print("\nEvaluation completed successfully.")
print("Report saved: reports/final_model_comparison.csv")
