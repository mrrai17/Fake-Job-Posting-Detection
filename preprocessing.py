
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_fake_job_postings.csv")

# Combine job-related text
text_columns = [
    'title',
    'company_profile',
    'description',
    'requirements',
    'benefits'
]

df['combined_text'] = (
    df[text_columns]
    .fillna('')
    .agg(' '.join, axis=1)
    .str.lower()
)

# Feature 1: Requests involving personal bank accounts
df['personal_bank_request'] = df['combined_text'].str.contains(
    r'personal.{0,30}(bank|checking|savings).{0,30}account|'
    r'(bank|checking|savings).{0,30}account.{0,30}personal',
    regex=True
).astype(int)

# Feature 2: Upfront fees and deposits
df['upfront_payment'] = df['combined_text'].str.contains(
    r'(security|registration|application|processing|'
    r'equipment|training).{0,30}(fee|deposit|payment|charge)|'
    r'(fee|deposit|payment|charge).{0,30}(refundable|'
    r'before starting|before joining|registration)',
    regex=True
).astype(int)

# Feature 3: Cryptocurrency-related wording
df['crypto_payment'] = df['combined_text'].str.contains(
    r'cryptocurrency|crypto wallet|bitcoin|ethereum|'
    r'digital currency',
    regex=True
).astype(int)

# Feature 4: Government identification requests
df['government_id_request'] = df['combined_text'].str.contains(
    r'government.{0,20}id|aadhaar|passport|'
    r'driver.?s license|national identity|'
    r'identity document',
    regex=True
).astype(int)

# Feature 5: High salary claims
df['high_salary_claim'] = df['combined_text'].str.contains(
    r'guaranteed.{0,30}(pay|salary|income|earnings)|'
    r'high.{0,20}(weekly|daily|monthly).{0,20}(pay|salary|income)|'
    r'earn.{0,30}per week|instant sign.?on bonus',
    regex=True
).astype(int)

# Feature 6: Unofficial communication channels
df['unofficial_contact'] = df['combined_text'].str.contains(
    r'(contact|message|text|reach).{0,40}(whatsapp|telegram)|'
    r'(whatsapp|telegram).{0,40}(contact|message|apply)',
    regex=True
).astype(int)

# Display feature distributions
features = [
    'personal_bank_request',
    'upfront_payment',
    'crypto_payment',
    'government_id_request',
    'high_salary_claim',
    'unofficial_contact'
]

print("\nIMPROVED FEATURE ENGINEERING")
print("=" * 45)

for feature in features:
    print(f"\n{feature}")
    print(df[feature].value_counts())

# Save new dataset
df.to_csv(
    "dataset/feature_engineered_jobs.csv",
    index=False
)

print("\nFeature-engineered dataset saved successfully!")
print("Dataset Shape:", df.shape)
