
import pandas as pd
import joblib
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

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

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Create TF-IDF vectorizer
tfidf = TfidfVectorizer(
    stop_words='english',
    max_features=10000
)

X_train_tfidf = tfidf.fit_transform(X_train)

# Train final Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    class_weight='balanced',
    random_state=42
)

print("Training Final Model...")

model.fit(X_train_tfidf, y_train)

# Selected classification threshold
threshold = 0.6

# Create models folder if it does not exist
os.makedirs("models", exist_ok=True)

# Save model, vectorizer and threshold
joblib.dump(model, "models/fake_job_model.pkl")
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")
joblib.dump(threshold, "models/threshold.pkl")

print("\nFinal Model Trained Successfully!")
print("Model saved successfully!")
print("TF-IDF Vectorizer saved successfully!")
print("Threshold saved successfully!")
print("\nSelected Threshold:", threshold)
