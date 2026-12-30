# Loan Prediction App | Loan Sphere

This API predicts whether a US lender would approve a mortgage application, and it tells you why. It learned from 1.75 million real applications that lenders reported to the government under the Home Mortgage Disclosure Act (HMDA).

## Results

The model trained on 2022 and 2023 loans. I tuned it on 2024 and tested it once on 788,386 loans from 2025.

| Test on 2025 loans | Result |
|---|---|
| AUC | 0.826 |
| AUC when property value is left blank | 0.816 |
| AUC using only debt to income | 0.677 |
| Approved loans it gets right | 91% |
| Denied loans it gets right | 54% |

The probabilities are honest too. When the model says 80 to 90%, lenders approved 86% of those loans.

Full numbers are in [reports/evaluation.json](reports/evaluation.json).

## How it works

1. You send the loan details to the API.
2. The API estimates the monthly payment and works out debt to income, loan to income and loan to value.
3. An XGBoost model returns the chance of approval.
4. The API returns a decision with the three factors that mattered most.

Training and the API share one file for feature code, so both always use the same units. The model also follows rules that match common sense. Raising your income never lowers your score, and adding debt never raises it. That rule cost 0.006 AUC and it was worth it.

## Run it locally

```bash
git clone https://github.com/Arsh624/loan-prediction-app.git
cd loan-prediction-app
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Use Python 3.12 or newer. On Windows, activate with `venv\Scripts\activate`.

With Docker

```bash
docker build -t loan-predictor-app -f dockerfile .
docker run -p 8080:8080 loan-predictor-app
```

## API

```
POST /predict
Content-Type: application/json

{
  "loan_amount": 300000,
  "loan_term": 30,
  "income": 9000,
  "monthly_debt": 500,
  "property_value": 400000,
  "occupancy_type": "Principal Residence",
  "loan_purpose": "Home Purchase",
  "state": "CO"
}
```

| Field | What to send |
|---|---|
| `loan_amount` | Dollars |
| `loan_term` | Years |
| `income` | Dollars per month before tax |
| `monthly_debt` | Dollars per month, without the new loan payment or a mortgage you are refinancing |
| `occupancy_type` | `Principal Residence`, `Second Residence` or `Investment Property` |
| `loan_purpose` | `Home Purchase`, `Refinancing`, `Home Improvement` or `Other` |
| `state` | Two letter code, including DC |
| `property_value` | Optional, in dollars |
| `interest_rate` | Optional yearly percent, 6.625 if you leave it out |

The response

```json
{
  "prediction": "Your loan for $300,000 has been Approved",
  "approved": true,
  "probability_of_approval": 0.9695,
  "approval_threshold": 0.74,
  "estimated_monthly_payment": 1920.93,
  "debt_to_income": 26.9,
  "reasons": [
    {
      "effect": "helps",
      "reason": "Loan purpose is Home Purchase"
    },
    {
      "effect": "helps",
      "reason": "Debt payments take 27% of income"
    },
    {
      "effect": "helps",
      "reason": "Loan amount of $300,000"
    }
  ]
}
```

If a field is wrong, you get a 400 that names the field and the values it accepts.

## Fairness

The model never sees race, ethnicity or sex. I still checked how it treats each group on the 2025 loans, because leaving a column out does not make a model fair.

| Group | Lenders approved | Model approves | Ratio to White applicants |
|---|---|---|---|
| White | 86.3% | 85.2% | 1.00 |
| Asian | 86.4% | 89.0% | 1.05 |
| Black or African American | 73.5% | 74.2% | 0.87 |
| American Indian or Alaska Native | 77.0% | 78.4% | 0.92 |
| Native Hawaiian or Other Pacific Islander | 75.9% | 77.6% | 0.91 |

Every group stays above the 0.80 ratio that reviewers often use as a warning line. A gap remains, though. Black applicants whose loans were approved get a wrong rejection 14% of the time, compared with 9% for White applicants. The model learned from past lending decisions, so it carries their patterns.

## Limits

HMDA does not publish credit scores, and lenders rely on them heavily. That caps how accurate this model can get. It covers site built homes with one to four units, and it leaves out business loans, reverse mortgages and lines of credit. I dropped applications with missing income, debt or property value.

This is a learning project. Do not use it to make real lending decisions.

## Train it yourself

```bash
pip install -r requirements-dev.txt
python training/download_data.py
python training/train.py
python training/evaluate.py
pytest
```

The download takes a 15% sample from every state and DC for 2022 to 2025. It streams several gigabytes and keeps about 60 MB.

## Tech stack

Python, Flask, XGBoost, pandas, scikit-learn, Docker, GitHub Actions and Google Cloud Run. The React frontend runs on Vercel.

## Credits

Graduate students at the **University of Colorado Boulder** created this as part of Loan Sphere.

* **Archit Shukla** built the loan approval model, the API and the deployment
* **Team** built the frontend, the historical and time series models, and the UX design

## License

MIT License. You can use and modify it freely.
