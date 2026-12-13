
import pandas as pd
import re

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

# Define six contextual fraud detection rules
rules = {
    "Personal Account Transaction":
        r"(?:personal|own|private).{0,40}"
        r"(?:bank account|checking account|savings account)|"
        r"(?:bank account|checking account|savings account).{0,40}"
        r"(?:receive|transfer|route|process|company funds|payments)",

    "Payment Before Employment":
        r"(?:pay|payment|deposit|fee|charge).{0,50}"
        r"(?:before joining|before starting|registration|"
        r"employment|job|onboarding)|"
        r"(?:registration|security|equipment).{0,30}"
        r"(?:fee|deposit|payment)",

    "Sensitive Financial Request":
        r"(?:bank details|bank account details|"
        r"account number|card details|"
        r"online banking credentials)",

    "Crypto Transaction":
        r"(?:transfer|receive|send|payment).{0,40}"
        r"(?:cryptocurrency|crypto wallet|bitcoin)|"
        r"(?:cryptocurrency|crypto wallet|bitcoin).{0,40}"
        r"(?:transfer|receive|send|payment)",

    "Company Check Purchase":
        r"(?:company check|company cheque).{0,80}"
        r"(?:purchase|buy|equipment|laptop|software)",

    "High Pay and Low Hours":
        r"(?:guaranteed.{0,30}(?:high\s+)?(?:pay|salary|income)|"
        r"high\s+(?:weekly\s+)?(?:pay|salary|income)|"
        r"₹\s*[\d,]+.{0,40}(?:per week|weekly)|"
        r"(?:per week|weekly).{0,40}₹\s*[\d,]+)"
}

# Actual target values
y_true = df["fraudulent"].astype(int)

print("\nCONTEXTUAL RULE EVALUATION")
print("=" * 55)

print("\nTotal records:", len(df))
print("Genuine jobs:", (y_true == 0).sum())
print("Fraudulent jobs:", (y_true == 1).sum())

results = []

# Evaluate each rule separately
for feature, pattern in rules.items():

    y_pred = df["combined_text"].str.contains(
        pattern,
        regex=True
    ).astype(int)

    tp = ((y_true == 1) & (y_pred == 1)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    fn = ((y_true == 1) & (y_pred == 0)).sum()
    tn = ((y_true == 0) & (y_pred == 0)).sum()

    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )

    results.append({
        "Feature": feature,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1 Score": round(f1, 4)
    })

# Display results
results_df = pd.DataFrame(results)

print("\nINDIVIDUAL RULE PERFORMANCE")
print("=" * 55)
print(results_df.to_string(index=False))

# Evaluate all rules together
all_predictions = pd.DataFrame({
    feature: df["combined_text"].str.contains(
        pattern,
        regex=True
    ).astype(int)
    for feature, pattern in rules.items()
})

combined_prediction = all_predictions.max(axis=1)

tp = ((y_true == 1) & (combined_prediction == 1)).sum()
fp = ((y_true == 0) & (combined_prediction == 1)).sum()
fn = ((y_true == 1) & (combined_prediction == 0)).sum()
tn = ((y_true == 0) & (combined_prediction == 0)).sum()

precision = tp / (tp + fp) if (tp + fp) else 0
recall = tp / (tp + fn) if (tp + fn) else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) else 0
)

print("\nCOMBINED RULE PERFORMANCE")
print("=" * 55)

print("True Positives:", tp)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Negatives:", tn)
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

# Save evaluation report
results_df.to_csv(
    "reports/contextual_rules_evaluation.csv",
    index=False
)

print("\nEvaluation report saved successfully!")
print("Location: reports/contextual_rules_evaluation.csv")
