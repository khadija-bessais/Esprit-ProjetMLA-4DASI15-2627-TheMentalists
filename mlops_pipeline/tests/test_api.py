import pytest
from fastapi.testclient import TestClient

from app import EXAMPLE, create_app


@pytest.fixture(scope="module")
def client(artifacts):
    with TestClient(create_app(artifacts)) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and len(r.json()["model_version"]) == 12


def test_example_is_first_patient_and_malignant(client, df):
    assert EXAMPLE == pytest.approx(df.drop(columns="Diagnosis").iloc[0].to_dict())
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200 and r.json()["zone"] == "malignant"


def test_benign_patient(client, df, split):
    benign = split[1][split[3] == 0].iloc[0]
    assert client.post("/predict", json=benign.to_dict()).json()["probability_malignant"] < 0.5


@pytest.mark.parametrize("change", [{"radius1": -1}, {"radius1": "abc"}, {"radius1": None}, {"inconnu": 1}])
def test_invalid_input_is_rejected(client, change):
    assert client.post("/predict", json={**EXAMPLE, **change}).status_code == 422


def test_missing_measure_is_rejected(client):
    assert client.post("/predict", json={k: v for k, v in EXAMPLE.items() if k != "area3"}).status_code == 422
