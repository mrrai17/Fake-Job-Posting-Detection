
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_fake_job_postings.csv")

# Combine all job-related text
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
    .agg(" ".join, axis=1)
    .str.lower()
)

# Feature 1: Personal account used for company transactions
df["personal_account_transaction"] = (
    df["combined_text"].str.contains(
        r"(personal|own|private).{0,40}"
        r"(bank account|checking account|savings account)|"
        r"(bank account|checking account|savings account).{0,40}"
        r"(receive|transfer|route|process|company funds|payments)",
        regex=True
    )
).astype(int)

# Feature 2: Payment required before employment
df["payment_before_employment"] = (
    df["combined_text"].str.contains(
        r"(pay|payment|deposit|fee|charge).{0,50}"
        r"(before joining|before starting|registration|"
        r"employment|job|onboarding)|"
        r"(registration|security|equipment).{0,30}"
        r"(fee|deposit|payment)",
        regex=True
    )
).astype(int)

# Feature 3: Sensitive financial information requests
df["sensitive_financial_request"] = (
    df["combined_text"].str.contains(
        r"(bank details|bank account details|"
        r"account number|card details|"
        r"online banking credentials)",
        regex=True
    )
).astype(int)

# Feature 4: Money transfer through cryptocurrency
df["crypto_transaction"] = (
    df["combined_text"].str.contains(
        r"(transfer|receive|send|payment).{0,40}"
        r"(cryptocurrency|crypto wallet|bitcoin)|"
        r"(cryptocurrency|crypto wallet|bitcoin).{0,40}"
        r"(transfer|receive|send|payment)",
        regex=True
    )
).astype(int)

# Feature 5: High pay with very short working hours
df["high_pay_low_hours"] = (
    df["combined_text"].str.contains(
        r"(1|2|one|two).{0,15}"
        r"(hour|hours).{0,80}"
        r"(high pay|high salary|guaranteed pay|"
        r"per week|weekly pay)",
        regex=True
    )
).astype(int)

# Feature 6: Company cheque used to purchase equipment
df["company_check_purchase"] = (
    df["combined_text"].str.contains(
        r"(company check|company cheque).{0,80}"
        r"(purchase|buy|equipment|laptop|software)",
        regex=True
    )
).astype(int)

# Feature list
features = [
    "personal_account_transaction",
    "payment_before_employment",
    "sensitive_financial_request",
    "crypto_transaction",
    "high_pay_low_hours",
    "company_check_purchase"
]

# Display results
print("\nCONTEXTUAL FRAUD FEATURES")
print("=" * 50)

for feature in features:

    detected = df[df[feature] == 1]

    print(f"\nFeature: {feature}")
    print("Total detected:", len(detected))

    if len(detected) > 0:
        fraud_count = detected["fraudulent"].sum()

        fraud_rate = detected["fraudulent"].mean() * 100

        print("Fraudulent records:", fraud_count)
        print("Genuine records:", len(detected) - fraud_count)
        print("Fraud rate:", round(fraud_rate, 2), "%")

# Save separately
df.to_csv(
    "dataset/contextual_features.csv",
    index=False
)

print("\nContextual feature dataset saved successfully!")
print("Dataset Shape:", df.shape)
