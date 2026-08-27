"""Inference for the Phase 2 hierarchical detector artifact.

The binary head decides human-vs-AI. The vendor head is evaluated only after the
binary head enters the confident-AI band. This prevents vendor confusion from
changing the basic AI probability and preserves the product's abstention behavior.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import scipy.sparse as sp

from src.vendor_detect.features import LUAR_UPWEIGHT, LuarEncoder
from src.vendor_detect.infer import (
    AI_CONFIDENT_THRESHOLD,
    HUMAN_CONFIDENT_THRESHOLD,
    VENDOR_MARGIN,
    VENDOR_PROBABILITY_FLOOR,
)


@dataclass
class HierarchicalArtifact:
    detector_head: object
    vendor_head: object
    tfidf: object
    luar: LuarEncoder


@dataclass
class HierarchicalResult:
    p_human: float
    p_ai: float
    confidence_band: str
    vendor: str | None
    vendor_probabilities: dict[str, float]
    architecture: str = "hierarchical-v1"
    disclaimer: str = field(
        default=(
            "This result is a screening signal for human review, not proof of AI use. "
            "Vendor attribution is shown only after the independent AI detector is "
            "confident and the vendor head clears its own probability and margin gates."
        )
    )


def load_hierarchical_detector(model_path: str, *, device: str | None = None) -> HierarchicalArtifact:
    raw = joblib.load(model_path)
    if raw.get("architecture") != "hierarchical":
        raise ValueError("Artifact is not a hierarchical detector")
    return HierarchicalArtifact(
        detector_head=raw["detector_head"],
        vendor_head=raw["vendor_head"],
        tfidf=raw["tfidf"],
        luar=LuarEncoder(device=device),
    )


def _transform(artifact: HierarchicalArtifact, texts: list[str]):
    tfidf = artifact.tfidf.transform(texts)
    luar = artifact.luar.encode(texts) * LUAR_UPWEIGHT
    return sp.hstack([tfidf, sp.csr_matrix(luar)], format="csr")


def classify_hierarchical_batch(
    artifact: HierarchicalArtifact,
    texts: list[str],
) -> list[HierarchicalResult]:
    x = _transform(artifact, texts)
    detector_matrix = artifact.detector_head.predict_proba(x)
    detector_classes = list(artifact.detector_head.classes_)
    ai_index = detector_classes.index("ai")

    results: list[HierarchicalResult] = []
    confident_ai_indexes: list[int] = []
    for index, row in enumerate(detector_matrix):
        p_ai = float(row[ai_index])
        p_human = 1.0 - p_ai
        if p_human >= HUMAN_CONFIDENT_THRESHOLD:
            band = "confident_human"
        elif p_ai >= AI_CONFIDENT_THRESHOLD:
            band = "confident_ai"
            confident_ai_indexes.append(index)
        else:
            band = "review"
        results.append(
            HierarchicalResult(
                p_human=p_human,
                p_ai=p_ai,
                confidence_band=band,
                vendor=None,
                vendor_probabilities={},
            )
        )

    if confident_ai_indexes:
        vendor_matrix = artifact.vendor_head.predict_proba(x[confident_ai_indexes])
        vendor_classes = list(artifact.vendor_head.classes_)
        for result_index, row in zip(confident_ai_indexes, vendor_matrix):
            probabilities = {
                label: float(probability)
                for label, probability in zip(vendor_classes, row)
            }
            ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
            top_vendor, top_probability = ranked[0]
            runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
            vendor = None
            if (
                top_probability >= VENDOR_PROBABILITY_FLOOR
                and top_probability - runner_up >= VENDOR_MARGIN
            ):
                vendor = top_vendor
            results[result_index].vendor = vendor
            results[result_index].vendor_probabilities = probabilities

    return results


def classify_hierarchical(artifact: HierarchicalArtifact, text: str) -> HierarchicalResult:
    return classify_hierarchical_batch(artifact, [text])[0]
