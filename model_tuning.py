
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_fake_job_postings.csv")

# Combine text columns
text_columns = [
    'title',
    'company_profile',
    'description',
    'requirements',
    'benefits'
]

df['combined_text'] = df[text_columns].fillna('').agg(' '.join, axis=1)

X = df['combined_text']
y = df['fraudulent']

# First split: 80% development, 20% final testing
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Second split: 80% training, 20% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev,
    test_size=0.20,
    random_state=42,
    stratify=y_dev
)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# TF-IDF
tfidf = TfidfVectorizer(
    stop_words='english',
    max_features=10000
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)
X_test_tfidf = tfidf.transform(X_test)

# Train Logistic Regression
model = LogisticRegression(
    max_iter=1000,
    class_weight='balanced',
    random_state=42
)

print("\nTraining model...")
model.fit(X_train_tfidf, y_train)

# Select threshold using validation data
val_probabilities = model.predict_proba(X_val_tfidf)[:, 1]

thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

print("\nVALIDATION RESULTS")
print("-------------------------")

for threshold in thresholds:
    val_predictions = (val_probabilities >= threshold).astype(int)

    print(f"\nThreshold: {threshold}")
    print("Precision:", precision_score(y_val, val_predictions))
    print("Recall:", recall_score(y_val, val_predictions))
    print("F1 Score:", f1_score(y_val, val_predictions))

# Select threshold
selected_threshold = 0.6

print("\nSelected Threshold:", selected_threshold)

# Final evaluation on untouched test data
test_probabilities = model.predict_proba(X_test_tfidf)[:, 1]
test_predictions = (
    test_probabilities >= selected_threshold
).astype(int)

print("\nFINAL TEST RESULTS")
print("-------------------------")

print("Accuracy:", accuracy_score(y_test, test_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    target_names=["Genuine", "Fraudulent"],
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions))
