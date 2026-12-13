
import pandas as pd

df = pd.read_csv("dataset/feature_engineered_jobs.csv")

feature = "high_salary_claim"

print("\nHIGH SALARY FEATURE ANALYSIS")
print("=" * 40)

detected = df[df[feature] == 1]

print("Total detected:", len(detected))
print("\nClass distribution:")
print(detected["fraudulent"].value_counts())

print("\nFraud rate among detected jobs:")
print(
    round(detected["fraudulent"].mean() * 100, 2),
    "%"
)

print("\nComparison with full dataset:")

print(
    "Overall fraud rate:",
    round(df["fraudulent"].mean() * 100, 2),
    "%"
)

print(
    "High-salary group fraud rate:",
    round(detected["fraudulent"].mean() * 100, 2),
    "%"
)

print("\nAnalysis completed!")
