from fastapi.testclient import TestClient

from src import detector_service
from src.vendor_detect.infer import ClassificationResult


def test_detector_service_maps_classifier_results(monkeypatch):
    monkeypatch.delenv("DETECTOR_SERVICE_TOKEN", raising=False)
    monkeypatch.setattr(detector_service, "detector_artifact", lambda: object())
    monkeypatch.setattr(
        detector_service,
        "classify_batch",
        lambda _artifact, texts: [
            ClassificationResult(
                p_human=0.1,
                p_ai=0.9,
                confidence_band="confident_ai",
                vendor="gpt",
                vendor_probabilities={"gpt": 0.7, "claude": 0.1, "gemini": 0.1},
            )
            for _ in texts
        ],
    )

    client = TestClient(detector_service.app)
    response = client.post("/classify", json={"texts": ["sample text"]})

    assert response.status_code == 200
    assert response.json()["results"][0]["confidenceBand"] == "confident_ai"
    assert response.json()["results"][0]["vendor"] == "gpt"
    assert response.json()["results"][0]["pAi"] == 0.9


def test_detector_service_requires_token_when_configured(monkeypatch):
    monkeypatch.setenv("DETECTOR_SERVICE_TOKEN", "secret-token")

    client = TestClient(detector_service.app)
    response = client.post("/classify", json={"texts": ["sample text"]})

    assert response.status_code == 401


def test_detector_service_accepts_configured_token(monkeypatch):
    monkeypatch.setenv("DETECTOR_SERVICE_TOKEN", "secret-token")
    monkeypatch.setattr(detector_service, "detector_artifact", lambda: object())
    monkeypatch.setattr(
        detector_service,
        "classify_batch",
        lambda _artifact, texts: [
            ClassificationResult(
                p_human=0.95,
                p_ai=0.05,
                confidence_band="confident_human",
                vendor=None,
                vendor_probabilities={"gpt": 0.01, "claude": 0.01, "gemini": 0.01},
            )
            for _ in texts
        ],
    )

    client = TestClient(detector_service.app)
    response = client.post("/classify", json={"texts": ["sample text"]}, headers={"authorization": "Bearer secret-token"})

    assert response.status_code == 200
    assert response.json()["results"][0]["confidenceBand"] == "confident_human"
