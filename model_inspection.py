
import joblib
import numpy as np

# Load the trained model and TF-IDF vectorizer
model = joblib.load("models/fake_job_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")

# Get all words and their model coefficients
words = tfidf.get_feature_names_out()
coefficients = model.coef_[0]

# Sort words by their coefficients
sorted_indices = np.argsort(coefficients)

print("\nTOP 20 WORDS ASSOCIATED WITH GENUINE JOBS")
print("------------------------------------------")

for index in sorted_indices[:20]:
    print(f"{words[index]:30s} {coefficients[index]:.4f}")

print("\nTOP 20 WORDS ASSOCIATED WITH FRAUDULENT JOBS")
print("---------------------------------------------")

for index in sorted_indices[-20:][::-1]:
    print(f"{words[index]:30s} {coefficients[index]:.4f}")
