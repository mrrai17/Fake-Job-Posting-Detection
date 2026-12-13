
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_fake_job_postings.csv")

# Combine job-related text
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

# Define three promising patterns
patterns = {
    "No Experience Required":
        r"no experience required|no prior experience|"
        r"without experience",

    "Registration or Security Fee":
        r"registration fee|security deposit|"
        r"application fee|processing fee",

    "High Salary":
        r"high salary|guaranteed salary|"
        r"high pay|earnings per week|"
        r"salary of|per week"
}

# Create binary detection columns
for name, pattern in patterns.items():

    column_name = name.lower().replace(" ", "_")

    df[column_name] = df["combined_text"].str.contains(
        pattern,
        regex=True
    ).astype(int)


# Analyze individual and combined patterns
columns = [
    "no_experience_required",
    "registration_or_security_fee",
    "high_salary"
]

print("\nCOMBINED FRAUD PATTERN ANALYSIS")
print("=" * 60)

# Individual pattern counts
for column in columns:

    detected = df[df[column] == 1]

    print(f"\n{column.upper()}")
    print("Total:", len(detected))
    print("Fraudulent:", (detected["fraudulent"] == 1).sum())
    print("Genuine:", (detected["fraudulent"] == 0).sum())


# Analyze every combination
print("\nPATTERN COMBINATIONS")
print("=" * 60)

grouped = df.groupby(columns, observed=True).agg(
    Total_Jobs=("fraudulent", "size"),
    Fraudulent=("fraudulent", "sum")
).reset_index()

grouped["Genuine"] = (
    grouped["Total_Jobs"] - grouped["Fraudulent"]
)

grouped["Fraud_Rate_Percent"] = (
    grouped["Fraudulent"] / grouped["Total_Jobs"] * 100
).round(2)

grouped = grouped.sort_values(
    by="Fraud_Rate_Percent",
    ascending=False
)

print(grouped.to_string(index=False))


# Save results
grouped.to_csv(
    "reports/combined_pattern_analysis.csv",
    index=False
)

print("\nAnalysis completed successfully!")
print("Report saved: reports/combined_pattern_analysis.csv")
