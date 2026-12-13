
import pandas as pd

# Suspicious external job posting
job_text = """
Remote Data Entry and Virtual Financial Assistant.
Use your personal bank account for processing payments.
Applicants must pay a refundable security deposit.
Send bank details and government-issued ID.
Payments through cryptocurrency.
Guaranteed high pay for one to two hours of work.
Company check provided to purchase laptop and software.
Contact HR through WhatsApp or Telegram.
"""

job_text = job_text.lower()

# Contextual feature patterns
features = {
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

    "High Pay and Low Hours":
        r"(?:high pay|high salary|guaranteed pay|"
        r"per week|weekly pay).{0,80}"
        r"(?:1|2|one|two).{0,15}(?:hour|hours)|"
        r"(?:1|2|one|two).{0,15}(?:hour|hours).{0,80}"
        r"(?:high pay|high salary|guaranteed pay|"
        r"per week|weekly pay)",

    "Company Check Purchase":
        r"(?:company check|company cheque).{0,80}"
        r"(?:purchase|buy|equipment|laptop|software)"
}

print("\nEXTERNAL JOB CONTEXTUAL TEST")
print("=" * 45)

for feature, pattern in features.items():

    detected = pd.Series([job_text]).str.contains(
        pattern,
        regex=True
    ).iloc[0]

    print(f"{feature}: {'DETECTED' if detected else 'NOT DETECTED'}")

print("\nTest completed!")
