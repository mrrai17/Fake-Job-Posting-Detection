
import joblib
import numpy as np

# Load trained model and TF-IDF vectorizer
model = joblib.load("models/fake_job_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
threshold = joblib.load("models/threshold.pkl")

# Exact job posting used for testing
title = """
Remote Data Entry & Virtual Financial Assistant – Immediate Start!
"""

company_profile = """
Apex Global Holdings & Logistics is a premier, fast-growing
international supply chain and e-commerce firm headquartered
in London with expanding operations across India and North America.
Founded in 2024, we pride ourselves on empowering remote teams
to achieve financial freedom while managing seamless global transactions.
"""

description = """
We are urgently hiring motivated individuals to join our remote
administrative team! As a Remote Data Entry & Virtual Financial Assistant,
you will be responsible for processing daily client invoices, verifying
customer data, and assisting with payment routing via your personal bank
account or crypto wallet to ensure fast regional transfers.
No prior experience is necessary—our team provides a 1-hour paid
training session via Telegram before you start.

To get started immediately, applicants must message our Senior HR Director
on WhatsApp (+44 7700 900077) or Telegram (@HR_ApexGlobal_Official)
with their full name, age, and bank name. Upon passing a quick
5-minute chat interview, you will receive a company check to purchase
your required home-office software and laptop from our certified vendor.
"""

requirements = """
Must be 18 years or older.
Must have a smartphone, reliable internet connection,
and an active personal checking/savings account.
Ability to work 1 to 2 hours per day from home.
Willingness to pay a refundable ₹2,500 ($30) security deposit
for employee portal registration and ID badge issuance
(reimbursed with your first paycheck).
Must send a clear photo of a government-issued ID
(Aadhaar, Passport, or Driver's License) and bank details during onboarding.
"""

benefits = """
Guaranteed high pay: ₹45,000 – ₹65,000 per week ($550 – $800/week)
for part-time work!
Daily payouts via UPI, bank transfer, or cryptocurrency.
100% remote work with zero strict deadlines.
Instant sign-on bonus of ₹10,000 after completing your first transaction.
Free latest-model MacBook Pro and iPhone provided after 30 days.
"""

# Combine text in the same order used during training
job_text = (
    title + " " +
    company_profile + " " +
    description + " " +
    requirements + " " +
    benefits
)

# Convert text into TF-IDF features
job_tfidf = tfidf.transform([job_text])

# Calculate prediction probabilities
probabilities = model.predict_proba(job_tfidf)[0]

genuine_probability = probabilities[0] * 100
fraud_probability = probabilities[1] * 100

print("\nJOB PREDICTION")
print("------------------------------")
print(f"Genuine Probability: {genuine_probability:.2f}%")
print(f"Fraud Probability: {fraud_probability:.2f}%")
print(f"Selected Threshold: {threshold}")

if probabilities[1] >= threshold:
    print("Prediction: Potentially Fraudulent Job")
else:
    print("Prediction: Likely Genuine Job")

# Get model vocabulary and coefficients
words = tfidf.get_feature_names_out()
coefficients = model.coef_[0]

# Get TF-IDF values for this job
feature_values = job_tfidf.toarray()[0]

# Calculate each word's contribution
contributions = feature_values * coefficients

# Identify words present in vocabulary
present_indices = np.where(feature_values > 0)[0]

# Sort contributions
sorted_indices = present_indices[
    np.argsort(contributions[present_indices])
]

print("\nTOP 20 WORDS PUSHING TOWARDS GENUINE")
print("------------------------------------")

for index in sorted_indices[:20]:
    print(
        f"{words[index]:25s} "
        f"Contribution: {contributions[index]:.4f}"
    )

print("\nTOP 20 WORDS PUSHING TOWARDS FRAUD")
print("----------------------------------")

for index in sorted_indices[-20:][::-1]:
    print(
        f"{words[index]:25s} "
        f"Contribution: {contributions[index]:.4f}"
    )

# Identify words not present in model vocabulary
job_words = set(
    word.lower()
    for word in job_text.split()
)

vocabulary = set(words)

print("\nVOCABULARY COVERAGE")
print("-------------------")
print("Total vocabulary features:", len(words))
print("Features present in this job:", len(present_indices))
print("Features not matched:", len(words) - len(present_indices))
