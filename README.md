# Loan Sphere | Mortgage Approval API

[![Tests](https://github.com/Arsh624/loan-prediction-app/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Arsh624/loan-prediction-app/actions/workflows/tests.yml)

**Would a US lender approve this mortgage, and why?** Send the loan details and get a decision, a probability and the three factors that mattered most.

The model learned from 1.75 million real applications that lenders reported under the Home Mortgage Disclosure Act (HMDA). I then tested it on 788,386 loans from 2025, a year it had never seen.

| AUC on 2025 loans | Approved loans it gets right | Denied loans it gets right |
|:---:|:---:|:---:|
| **0.826** | **91%** | **54%** |

[Try it](#try-it) | [How it works](#how-it-works) | [Results](#results) | [Fairness](#fairness) | [Train it yourself](#train-it-yourself)

## Try it

You need Python 3.12 or newer.

```bash
git clone https://github.com/Arsh624/loan-prediction-app.git
cd loan-prediction-app
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

On Windows, activate with `venv\Scripts\activate`. If you prefer Docker, run this instead.

```bash
docker build -t loan-predictor-app -f dockerfile .
docker run -p 8080:8080 loan-predictor-app
```

Then open a second terminal and ask about a loan.

```bash
curl http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"loan_amount": 300000, "loan_term": 30, "income": 9000, "monthly_debt": 500, "property_value": 400000, "occupancy_type": "Principal Residence", "loan_purpose": "Home Purchase", "state": "CO"}'
```

You get this back.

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

Now drop `income` to 2500. The same loan gets rejected, and the top reason tells you that debt payments would take 97% of income.

## How it works

```mermaid
flowchart LR
    A[Loan details] --> B[Check every field]
    B --> C[Estimate payment<br/>and debt ratios]
    C --> D[XGBoost model]
    D --> E[Probability]
    D --> F[Top 3 reasons]
    E --> G[Decision]
```

Three choices shaped this project.

**One file for features.** Training and the API both use `features.py`, so income, loan term and debt always arrive in the units the model learned from.

**Rules that match common sense.** Raising your income never lowers your score, and adding debt never raises it. The model has to follow this, and it cost only 0.006 AUC.

**Testing on the future.** Random splits make a model look better than it is. I trained on 2022 and 2023, tuned on 2024 and kept 2025 for one final test.

## Results

| Model | AUC on 2025 loans |
|---|---|
| Debt to income alone | 0.677 |
| This model without property value | 0.816 |
| **This model** | **0.826** |

You can trust the probabilities as well. This table groups the 2025 loans by predicted chance and compares each group with what lenders really did.

| Predicted chance | Loans | Average prediction | Really approved |
|---|---|---|---|
| 0 to 10% | 22,400 | 4% | 5% |
| 10 to 20% | 7,735 | 14% | 14% |
| 20 to 30% | 6,264 | 25% | 27% |
| 30 to 40% | 8,306 | 35% | 37% |
| 40 to 50% | 12,246 | 45% | 48% |
| 50 to 60% | 19,975 | 55% | 60% |
| 60 to 70% | 29,363 | 66% | 68% |
| 70 to 80% | 74,108 | 76% | 76% |
| 80 to 90% | 174,398 | 85% | 86% |
| 90 to 100% | 433,591 | 95% | 95% |

The full report lives in [reports/evaluation.json](reports/evaluation.json).

## Fairness

The model never sees race, ethnicity or sex. Leaving those columns out does not make a model fair, so I measured how it treats each group.

| Group | Lenders approved | Model approves | Ratio to White applicants |
|---|---|---|---|
| White | 86.3% | 85.2% | 1.00 |
| Asian | 86.4% | 89.0% | 1.05 |
| Black or African American | 73.5% | 74.2% | 0.87 |
| American Indian or Alaska Native | 77.0% | 78.4% | 0.92 |
| Native Hawaiian or Other Pacific Islander | 75.9% | 77.6% | 0.91 |

Every group stays above the 0.80 ratio that reviewers often use as a warning line. A gap remains, though. Black applicants whose loans were approved get a wrong rejection 14% of the time, compared with 9% for White applicants. The model learned from past lending decisions, so it carries their patterns.

## API reference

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

| Field | Required | What to send |
|---|:---:|---|
| `loan_amount` | Yes | Dollars |
| `loan_term` | Yes | Years |
| `income` | Yes | Dollars per month before tax |
| `monthly_debt` | Yes | Dollars per month. Leave out the new loan payment and any mortgage you are refinancing |
| `occupancy_type` | Yes | `Principal Residence`, `Second Residence` or `Investment Property` |
| `loan_purpose` | Yes | `Home Purchase`, `Refinancing`, `Home Improvement` or `Other` |
| `state` | Yes | Two letter code, including DC |
| `property_value` | No | Dollars. Sending it makes the prediction sharper |
| `interest_rate` | No | Yearly percent. The API uses 6.625 if you leave it out |

If a field is wrong, you get a 400 that names the field and the values it accepts.

## Train it yourself

```bash
pip install -r requirements-dev.txt
python training/download_data.py
python training/train.py
python training/evaluate.py
pytest
```

The download takes a 15% sample from every state and DC for 2022 to 2025. It streams several gigabytes and keeps about 60 MB. Training took about a minute on four cores.

## Project layout

| Path | What it does |
|---|---|
| `app.py` | Flask API |
| `features.py` | Feature code shared by training and the API |
| `training/` | Download, cleaning, training and evaluation |
| `model/` | Trained model and its settings |
| `reports/` | Results on the 2025 loans |
| `tests/` | Tests that GitHub Actions runs on every push |

## Limits

HMDA does not publish credit scores, and lenders rely on them heavily. That caps how accurate this model can get. It covers site built homes with one to four units, and it leaves out business loans, reverse mortgages and lines of credit. I dropped applications with missing income, debt or property value.

This is a learning project. Do not use it to make real lending decisions.

## Built with

Python, Flask, XGBoost, pandas, scikit-learn, Docker, GitHub Actions and Google Cloud Run. The React frontend runs on Vercel.

## Credits

Graduate students at the **University of Colorado Boulder** created this as part of Loan Sphere.

* **Archit Shukla** built the loan approval model, the API and the deployment
* **Team** built the frontend, the historical and time series models, and the UX design

## License

MIT License. You can use and modify it freely.
