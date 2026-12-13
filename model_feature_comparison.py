
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load feature-engineered dataset
df = pd.read_csv("dataset/feature_engineered_jobs.csv")

# Prepare text and target
X_text = df["combined_text"]
X_feature = df[["high_salary_claim"]]
y = df["fraudulent"]

# Split data: 64% training, 16% validation, 20% testing
X_dev_text, X_test_text, X_dev_feature, X_test_feature, y_dev, y_test = (
    train_test_split(
        X_text,
        X_feature,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
)

X_train_text, X_val_text, X_train_feature, X_val_feature, y_train, y_val = (
    train_test_split(
        X_dev_text,
        X_dev_feature,
        y_dev,
        test_size=0.20,
        random_state=42,
        stratify=y_dev
    )
)

print("Training records:", len(X_train_text))
print("Validation records:", len(X_val_text))
print("Testing records:", len(X_test_text))

# TF-IDF transformation
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

X_train_tfidf = tfidf.fit_transform(X_train_text)
X_val_tfidf = tfidf.transform(X_val_text)
X_test_tfidf = tfidf.transform(X_test_text)

# Convert additional feature into arrays
train_feature = X_train_feature.to_numpy()
val_feature = X_val_feature.to_numpy()
test_feature = X_test_feature.to_numpy()

# Model 1: Original TF-IDF model
model_original = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

# Model 2: TF-IDF + high salary feature
model_improved = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

print("\nTraining original model...")
model_original.fit(X_train_tfidf, y_train)

print("Training improved model...")
model_improved.fit(
    __import__("scipy").sparse.hstack(
        [X_train_tfidf, train_feature]
    ),
    y_train
)

# Evaluate using validation data
threshold = 0.6

original_val_prob = model_original.predict_proba(X_val_tfidf)[:, 1]

improved_val_prob = model_improved.predict_proba(
    __import__("scipy").sparse.hstack(
        [X_val_tfidf, val_feature]
    )
)[:, 1]

# Validation results
results = []

for name, probabilities in [
    ("Original Model", original_val_prob),
    ("Improved Model", improved_val_prob)
]:

    predictions = (probabilities >= threshold).astype(int)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(y_val, predictions, zero_division=0),
        "Recall": recall_score(y_val, predictions, zero_division=0),
        "F1 Score": f1_score(y_val, predictions, zero_division=0)
    })

print("\nVALIDATION MODEL COMPARISON")
print("=" * 60)

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# Final test evaluation
original_test_prob = model_original.predict_proba(X_test_tfidf)[:, 1]

improved_test_prob = model_improved.predict_proba(
    __import__("scipy").sparse.hstack(
        [X_test_tfidf, test_feature]
    )
)[:, 1]

print("\nFINAL TEST RESULTS")
print("=" * 60)

for name, probabilities in [
    ("Original Model", original_test_prob),
    ("Improved Model", improved_test_prob)
]:

    predictions = (probabilities >= threshold).astype(int)

    print(f"\n{name}")
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("Precision:", round(precision_score(y_test, predictions, zero_division=0), 4))
    print("Recall:", round(recall_score(y_test, predictions, zero_division=0), 4))
    print("F1 Score:", round(f1_score(y_test, predictions, zero_division=0), 4))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

print("\nMODEL COMPARISON COMPLETED!")
