import json
import re
from pathlib import Path

import pytest

from app import app

LOAN = {
    "loan_amount": 300000,
    "loan_term": 30,
    "income": 9000,
    "monthly_debt": 500,
    "property_value": 400000,
    "occupancy_type": "Principal Residence",
    "loan_purpose": "Home Purchase",
    "state": "CO"
}


@pytest.fixture
def client():
    return app.test_client()


def probability(client, **changes):
    response = client.post("/predict", json={**LOAN, **changes})
    assert response.status_code == 200, response.json
    return response.json["probability_of_approval"]


def test_strong_loan_is_approved(client):
    body = client.post("/predict", json=LOAN).json
    assert body["approved"] is True
    assert "Approved" in body["prediction"]
    assert len(body["reasons"]) == 3


def test_unaffordable_loan_is_rejected(client):
    body = client.post("/predict", json={**LOAN, "income": 2500}).json
    assert body["approved"] is False
    assert "Rejected" in body["prediction"]
    assert {"reason": f"Debt payments take {body['debt_to_income']:.0f}% of income", "effect": "hurts"} in body["reasons"]


def test_more_income_never_hurts(client):
    scores = [probability(client, income=i) for i in range(1000, 40001, 1000)]
    assert scores == sorted(scores)


def test_more_debt_never_helps(client):
    scores = [probability(client, monthly_debt=d) for d in range(0, 9001, 500)]
    assert scores == sorted(scores, reverse=True)


def test_property_value_and_rate_are_optional(client):
    loan = {k: v for k, v in LOAN.items() if k != "property_value"}
    response = client.post("/predict", json=loan)
    assert response.status_code == 200
    assert "property value" not in str(response.json["reasons"])


def test_state_can_be_lowercase(client):
    assert probability(client, state="co") == probability(client)


@pytest.mark.parametrize("field, value", [
    ("income", 0), ("income", "lots"), ("income", None), ("income", "nan"),
    ("loan_amount", -5), ("loan_term", 360), ("monthly_debt", -1),
    ("property_value", 5), ("occupancy_type", 1), ("loan_purpose", ["Other"]),
    ("state", "ZZ"), ("state", None)
])
def test_bad_values_name_the_field(client, field, value):
    response = client.post("/predict", json={**LOAN, field: value})
    assert response.status_code == 400
    assert list(response.json["fields"]) == [field]


@pytest.mark.parametrize("body", ["not json", "[1, 2]", ""])
def test_body_must_be_a_json_object(client, body):
    response = client.post("/predict", data=body, content_type="application/json")
    assert response.status_code == 400


def test_readme_example_works(client):
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    example = json.loads(re.search(r"application/json\s+(\{.*?\})", readme, re.S)[1])
    assert client.post("/predict", json=example).status_code == 200
