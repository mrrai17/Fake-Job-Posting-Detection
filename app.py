
from flask import Flask, render_template, request
import joblib
import re

app = Flask(__name__)

# Load trained model, vectorizer and threshold
model = joblib.load("models/fake_job_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
threshold = joblib.load("models/threshold.pkl")


# Contextual fraud detection patterns
contextual_features = {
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
        r"(?:purchase|buy|equipment|laptop|software)"
}


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    message = None
    fraud_probability = None
    genuine_probability = None
    contextual_warnings = []

    if request.method == "POST":

        # Get job details
        title = request.form.get("title", "")
        company_profile = request.form.get("company_profile", "")
        description = request.form.get("description", "")
        requirements = request.form.get("requirements", "")
        benefits = request.form.get("benefits", "")

        # Combine job details
        job_text = (
            title + " " +
            company_profile + " " +
            description + " " +
            requirements + " " +
            benefits
        )

        if not job_text.strip():

            message = "Please enter job details."

        else:

            # Existing ML model prediction
            job_tfidf = tfidf.transform([job_text])
            probabilities = model.predict_proba(job_tfidf)[0]

            genuine_probability = round(probabilities[0] * 100, 2)
            fraud_probability = round(probabilities[1] * 100, 2)

            if probabilities[1] >= threshold:
                prediction = "Potentially Fraudulent Job"
            else:
                prediction = "Likely Genuine Job"

            # Contextual risk detection
            job_text_lower = job_text.lower()

            for feature, pattern in contextual_features.items():

                if re.search(pattern, job_text_lower):
                    contextual_warnings.append(feature)

            # Check high pay and low working hours independently
            high_pay_pattern = (
                r"guaranteed.{0,30}(?:high\s+)?(?:pay|salary|income)|"
                r"high\s+(?:weekly\s+)?(?:pay|salary|income)|"
                r"₹\s*[\d,]+.{0,40}(?:per week|weekly)|"
                r"(?:per week|weekly).{0,40}₹\s*[\d,]+"
            )

            low_hours_pattern = (
                r"(?:1|2|one|two)\s*(?:to|-)\s*"
                r"(?:1|2|one|two)\s*hours?|"
                r"(?:1|2|one|two)\s*hours?\s+per\s+day"
            )

            has_high_pay = re.search(
                high_pay_pattern, job_text_lower
            )

            has_low_hours = re.search(
                low_hours_pattern, job_text_lower
            )

            if has_high_pay and has_low_hours:
                contextual_warnings.append(
                    "High Pay and Low Hours"
                )

    return render_template(
        "index.html",
        prediction=prediction,
        message=message,
        fraud_probability=fraud_probability,
        genuine_probability=genuine_probability,
        contextual_warnings=contextual_warnings
    )


if __name__ == "__main__":
    app.run(debug=True)
