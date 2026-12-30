import pytest

from features import FEATURES, bucket_dti, build_row, monthly_payment


@pytest.mark.parametrize("dti, bucket", [
    (0, 10), (19.9, 10), (20, 25), (30, 33), (35.9, 33),
    (36, 36), (43.7, 43), (49.9, 49), (50, 55), (60, 55), (60.1, 65), (300, 65)
])
def test_dti_buckets_match_hmda(dti, bucket):
    assert bucket_dti(dti) == bucket


def test_monthly_payment():
    assert monthly_payment(300_000, 30, 6) == pytest.approx(1798.65, abs=0.01)
    assert monthly_payment(12_000, 1, 0) == 1000


def test_income_becomes_yearly_thousands():
    row = build_row({
        "loan_amount": 192_000, "loan_term_years": 30, "monthly_income": 8000,
        "dti": 40, "property_value": 240_000, "occupancy_type": "Second Residence",
        "loan_purpose": "Refinancing", "state": "CA"
    }).iloc[0]
    assert list(row.index) == FEATURES
    assert row["income"] == 96
    assert row["loan_term"] == 360
    assert row["loan_to_income"] == 2
    assert row["loan_to_value"] == 80
    assert row["occupancy"] == 2
    assert row["purpose"] == 2
