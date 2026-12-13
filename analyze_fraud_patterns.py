
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_fake_job_postings.csv")

# Combine job-related text columns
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
    .str.lower()
)

print("\nFRAUD PATTERN ANALYSIS")
print("=" * 60)

print("\nDataset Information")
print("Total records:", len(df))
print("Genuine jobs:", (df["fraudulent"] == 0).sum())
print("Fraudulent jobs:", (df["fraudulent"] == 1).sum())


# Define patterns to investigate
patterns = {
    "Personal Bank Account":
        r"personal bank|own bank account|"
        r"personal checking|personal savings",

    "Registration or Security Fee":
        r"registration fee|security deposit|"
        r"application fee|processing fee",

    "Bank Details Request":
        r"bank details|bank account details|"
        r"account number|banking information",

    "Cryptocurrency":
        r"cryptocurrency|crypto wallet|"
        r"bitcoin|ethereum",

    "High Salary":
        r"high salary|guaranteed salary|"
        r"high pay|earnings per week|"
        r"salary of|per week",

    "Short Working Hours":
        r"1 to 2 hours|1-2 hours|"
        r"one to two hours|few hours per day",

    "WhatsApp or Telegram":
        r"whatsapp|telegram",

    "Government ID":
        r"aadhaar|passport|driver.?s license|"
        r"government.?issued id",

    "Company Check":
        r"company check|company cheque",

    "No Experience Required":
        r"no experience required|"
        r"no prior experience|"
        r"without experience"
}


# Analyze each pattern
results = []

for pattern_name, pattern in patterns.items():

    detected = df["combined_text"].str.contains(
        pattern,
        regex=True
    )

    total_detected = detected.sum()

    fraud_detected = (
        (detected) & (df["fraudulent"] == 1)
    ).sum()

    genuine_detected = (
        (detected) & (df["fraudulent"] == 0)
    ).sum()

    fraud_rate = (
        fraud_detected / total_detected * 100
        if total_detected > 0 else 0
    )

    results.append({
        "Pattern": pattern_name,
        "Total Detected": total_detected,
        "Fraudulent": fraud_detected,
        "Genuine": genuine_detected,
        "Fraud Rate (%)": round(fraud_rate, 2)
    })


# Display analysis
results_df = pd.DataFrame(results)

print("\nPATTERN-WISE ANALYSIS")
print("=" * 60)

print(results_df.to_string(index=False))


# Sort patterns by fraud rate
print("\nPATTERNS WITH HIGHEST FRAUD RATE")
print("=" * 60)

sorted_results = results_df.sort_values(
    by="Fraud Rate (%)",
    ascending=False
)

print(sorted_results.to_string(index=False))


# Save report
sorted_results.to_csv(
    "reports/fraud_pattern_analysis.csv",
    index=False
)

print("\nAnalysis completed successfully!")
print("Report saved: reports/fraud_pattern_analysis.csv")
