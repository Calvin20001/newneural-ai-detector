"""
Flagging-tool inference wrapper (guide section 4).

This is a design constraint, not a feature: the detector must never emit a
bare "AI: YES/NO" verdict. It outputs calibrated probabilities with a
confidence band and an explicit "requires human review" abstain band for the
uncertain middle. Vendor/model-family attribution is deliberately disabled in
product output: independent OOD audits showed it does not generalize well
enough to ship as a user-facing feature. Every result is framed as evidence
for a human reviewer, never a standalone judgment -- see
PangramReport.disclaimer, which is always present and non-empty.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import scipy.sparse as sp

from src.vendor_detect.features import LUAR_UPWEIGHT, LuarEncoder

# Guide section 3: the FPR loop treats "not confidently human" as
# P(human) below this threshold. Also used as the human-side confidence
# gate in classify() below. An initial product default -- like every
# other threshold in this project (see style_profile.py's severity bands),
# this needs calibration against real data, not treated as tuned.
HUMAN_CONFIDENT_THRESHOLD = 0.85

# AI-side confidence gate: P(AI) = 1 - P(human) at or above this is
# "confident AI." Below HUMAN_CONFIDENT_THRESHOLD and below this is the
# abstain/review band.
AI_CONFIDENT_THRESHOLD = 0.85

# Vendor probabilities remain available internally for research/evaluation,
# but product-facing ClassificationResult.vendor is always None. The old
# probability/margin gate was still wrong too often on OOD data, even after
# tightening, so shipping no model-name claim is the production-safe posture.
VENDOR_PROBABILITY_FLOOR = 1.01
VENDOR_MARGIN = 1.01

VENDOR_LABELS = ("gpt", "claude", "gemini")


@dataclass
class DetectorArtifact:
    head: object  # fitted sklearn LogisticRegression
    tfidf: object  # fitted sklearn FeatureUnion
    luar: LuarEncoder


def load_detector(model_path: str, *, device: str | None = None) -> DetectorArtifact:
    """Loads the persisted {"head", "which", "tfidf"} dict (guide section
    1a) and re-attaches a fresh LuarEncoder -- LUAR itself is never
    persisted, it's always re-loaded from HuggingFace at inference time,
    exactly as the guide specifies."""
    raw = joblib.load(model_path)
    return DetectorArtifact(head=raw["head"], tfidf=raw["tfidf"], luar=LuarEncoder(device=device))


def _combo_transform(artifact: DetectorArtifact, texts: list[str]) -> sp.csr_matrix:
    tfidf_matrix = artifact.tfidf.transform(texts)
    luar_matrix = artifact.luar.encode(texts) * LUAR_UPWEIGHT
    return sp.hstack([tfidf_matrix, sp.csr_matrix(luar_matrix)], format="csr")


def predict_proba(artifact: DetectorArtifact, texts: list[str]) -> list[dict[str, float]]:
    """Raw per-class probabilities, one dict per input text, keys are the
    4 class labels. This is the low-level primitive; classify() below is
    the actual product-facing flagging wrapper and should be preferred by
    callers outside this module."""
    X = _combo_transform(artifact, texts)
    proba_matrix = artifact.head.predict_proba(X)
    classes = list(artifact.head.classes_)
    return [dict(zip(classes, row)) for row in proba_matrix]


@dataclass
class ClassificationResult:
    """Product-facing result. Deliberately has no boolean is_ai/is_human
    field -- callers must read confidence_band, which always includes an
    explicit "review" state, so a caller can't accidentally collapse this
    into a bare yes/no."""

    p_human: float
    p_ai: float
    confidence_band: str  # "confident_human" | "confident_ai" | "review"
    vendor: str | None  # disabled in product output; always None
    vendor_probabilities: dict[str, float]
    disclaimer: str = field(
        default=(
            "This result is evidence for a human reviewer, not proof of AI use. "
            "Detectors are not reliable enough to be sole evidence of misconduct; "
            "pair this with process evidence (drafts, revision history, an oral "
            "discussion of the work) before drawing any conclusion, especially for "
            "non-native English writers, who are disproportionately false-flagged "
            "by AI detectors in general."
        )
    )


def classify(artifact: DetectorArtifact, text: str) -> ClassificationResult:
    """The actual flagging-tool entry point (guide section 4). Never
    returns a bare AI:YES/NO -- confidence_band always includes the
    "review" abstain state, and vendor attribution is withheld."""
    proba = predict_proba(artifact, [text])[0]
    p_human = proba.get("human", 0.0)
    p_ai = 1.0 - p_human

    if p_human >= HUMAN_CONFIDENT_THRESHOLD:
        band = "confident_human"
    elif p_ai >= AI_CONFIDENT_THRESHOLD:
        band = "confident_ai"
    else:
        band = "review"

    vendor_probs = {v: proba.get(v, 0.0) for v in VENDOR_LABELS}
    return ClassificationResult(
        p_human=p_human,
        p_ai=p_ai,
        confidence_band=band,
        vendor=None,
        vendor_probabilities=vendor_probs,
    )


def classify_batch(artifact: DetectorArtifact, texts: list[str]) -> list[ClassificationResult]:
    """Batched version of classify() -- one LUAR/TF-IDF pass for all
    texts, then the same per-text gating logic. Prefer this over calling
    classify() in a loop when scoring more than a few texts."""
    probas = predict_proba(artifact, texts)
    results = []
    for proba in probas:
        p_human = proba.get("human", 0.0)
        p_ai = 1.0 - p_human
        if p_human >= HUMAN_CONFIDENT_THRESHOLD:
            band = "confident_human"
        elif p_ai >= AI_CONFIDENT_THRESHOLD:
            band = "confident_ai"
        else:
            band = "review"

        vendor_probs = {v: proba.get(v, 0.0) for v in VENDOR_LABELS}
        results.append(
            ClassificationResult(
                p_human=p_human, p_ai=p_ai, confidence_band=band, vendor=None, vendor_probabilities=vendor_probs
            )
        )
    return results
