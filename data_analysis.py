import pandas as pd

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_fake_job_postings.csv")

# Display first 5 records
print("First 5 Records:")
print(df.head())

# Check dataset information
print("\nDataset Information:")
print(df.info())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Check target distribution
print("\nFraudulent Job Distribution:")
print(df['fraudulent'].value_counts())