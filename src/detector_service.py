"""HTTP service wrapper for the vendor detector.

The Cloudflare Worker cannot load the Python/sklearn/LUAR detector directly,
so production needs a separate inference service. This module is deliberately
thin: it exposes the existing src.vendor_detect.infer classify_batch() result
shape over HTTP without changing the detector's confidence-band or vendor
withholding behavior.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from src.vendor_detect.infer import classify_batch, load_detector


class ClassifyRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=20)


class DetectorResult(BaseModel):
    pHuman: float
    pAi: float
    confidenceBand: str
    vendor: str | None
    vendorProbabilities: dict[str, float]
    disclaimer: str


class ClassifyResponse(BaseModel):
    results: list[DetectorResult]


def _model_path() -> str:
    path = os.environ.get("DETECTOR_MODEL_PATH", "models/vendor_detect/luar_head.joblib")
    if not path:
        raise RuntimeError("DETECTOR_MODEL_PATH is empty")
    return path


def _device() -> str | None:
    return os.environ.get("DETECTOR_DEVICE") or None


def _api_token() -> str | None:
    return os.environ.get("DETECTOR_SERVICE_TOKEN") or None


@lru_cache(maxsize=1)
def detector_artifact():
    return load_detector(_model_path(), device=_device())


def require_token(authorization: Annotated[str | None, Header()] = None) -> None:
    token = _api_token()
    if not token:
        return
    if authorization != f"Bearer {token}":
        raise HTTPException(status_code=401, detail="missing or invalid detector service token")


app = FastAPI(title="newneural detector service")


@app.get("/health")
def health() -> dict[str, str]:
    return {"service": "newneural-detector", "status": "ok"}


@app.post("/classify", response_model=ClassifyResponse, dependencies=[Depends(require_token)])
def classify_endpoint(request: ClassifyRequest) -> ClassifyResponse:
    texts = [text.strip() for text in request.texts]
    if any(not text for text in texts):
        raise HTTPException(status_code=400, detail="texts must be non-empty")

    results = []
    for result in classify_batch(detector_artifact(), texts):
        raw = asdict(result)
        results.append(
            DetectorResult(
                pHuman=raw["p_human"],
                pAi=raw["p_ai"],
                confidenceBand=raw["confidence_band"],
                vendor=raw["vendor"],
                vendorProbabilities=raw["vendor_probabilities"],
                disclaimer=raw["disclaimer"],
            )
        )
    return ClassifyResponse(results=results)
