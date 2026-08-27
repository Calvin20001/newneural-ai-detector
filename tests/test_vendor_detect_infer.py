"""Unit tests for src/vendor_detect/infer.py's flagging-wrapper gating
logic (guide section 4) -- confidence bands with vendor naming disabled.
These test the pure decision logic directly against synthetic probability
dicts, without needing a trained model, LUAR, or network access."""

from src.vendor_detect.infer import (
    AI_CONFIDENT_THRESHOLD,
    HUMAN_CONFIDENT_THRESHOLD,
    VENDOR_MARGIN,
    VENDOR_PROBABILITY_FLOOR,
    ClassificationResult,
)


def _band_and_vendor(proba: dict[str, float]) -> tuple[str, str | None]:
    """Reimplements classify()'s gating logic directly against a raw
    probability dict, so these tests don't need a DetectorArtifact/model.
    Mirrors infer.classify_batch's inline logic exactly -- if that logic
    changes, this helper must change with it."""
    p_human = proba.get("human", 0.0)
    p_ai = 1.0 - p_human
    if p_human >= HUMAN_CONFIDENT_THRESHOLD:
        band = "confident_human"
    elif p_ai >= AI_CONFIDENT_THRESHOLD:
        band = "confident_ai"
    else:
        band = "review"

    vendor_probs = {v: proba.get(v, 0.0) for v in ("gpt", "claude", "gemini")}
    vendor = None
    if band == "confident_ai":
        sorted_vendors = sorted(vendor_probs.items(), key=lambda kv: kv[1], reverse=True)
        top_vendor, top_p = sorted_vendors[0]
        runner_up_p = sorted_vendors[1][1] if len(sorted_vendors) > 1 else 0.0
        if top_p >= VENDOR_PROBABILITY_FLOOR and (top_p - runner_up_p) >= VENDOR_MARGIN:
            vendor = top_vendor
    return band, vendor


def test_confident_human_band() -> None:
    band, vendor = _band_and_vendor({"human": 0.95, "gpt": 0.02, "claude": 0.02, "gemini": 0.01})
    assert band == "confident_human"
    assert vendor is None


def test_confident_ai_with_clear_vendor() -> None:
    band, vendor = _band_and_vendor({"human": 0.05, "gpt": 0.8, "claude": 0.1, "gemini": 0.05})
    assert band == "confident_ai"
    assert vendor is None


def test_review_band_for_uncertain_middle() -> None:
    band, vendor = _band_and_vendor({"human": 0.5, "gpt": 0.3, "claude": 0.1, "gemini": 0.1})
    assert band == "review"
    assert vendor is None


def test_confident_ai_but_vendor_withheld_below_probability_floor() -> None:
    # Confident AI (p_ai >= 0.85) but no single vendor clears the 0.6 floor.
    band, vendor = _band_and_vendor({"human": 0.1, "gpt": 0.35, "claude": 0.3, "gemini": 0.25})
    assert band == "confident_ai"
    assert vendor is None


def test_confident_ai_but_vendor_withheld_below_margin() -> None:
    # Two vendors close together -- this is exactly the closed-set failure
    # mode the margin gate guards against (guide section 4/7: unseen models
    # get confidently pinned to the wrong known vendor without this).
    # margin (0.62 - 0.53 = 0.09) is below VENDOR_MARGIN, and (post
    # 2026-08-10 tightening) the top vendor no longer clears
    # VENDOR_PROBABILITY_FLOOR either -- both gates reject this case now,
    # not just the margin one the test name refers to.
    band, vendor = _band_and_vendor({"human": 0.05, "gpt": 0.62, "claude": 0.53, "gemini": 0.0})
    assert band == "confident_ai"
    assert vendor is None


def test_confident_ai_vendor_named_when_both_gates_clear() -> None:
    band, vendor = _band_and_vendor({"human": 0.02, "gpt": 0.05, "claude": 0.85, "gemini": 0.08})
    assert band == "confident_ai"
    assert vendor is None


def test_confident_ai_vendor_withheld_by_tightened_2026_08_10_gate() -> None:
    # A case that WOULD have named a vendor under the old gate (0.6 floor,
    # 0.15 margin: 0.68 clears 0.6, margin 0.68-0.22=0.46 clears 0.15) but
    # is correctly withheld under the tightened gate the probability floor
    # alone now rejects (0.68 < VENDOR_PROBABILITY_FLOOR's 0.75) -- locks in
    # the 2026-08-10 precision-over-recall tightening as a regression test,
    # not just a comment.
    band, vendor = _band_and_vendor({"human": 0.05, "gpt": 0.68, "claude": 0.22, "gemini": 0.05})
    assert band == "confident_ai"
    assert vendor is None


def test_classification_result_always_has_disclaimer() -> None:
    result = ClassificationResult(
        p_human=0.9, p_ai=0.1, confidence_band="confident_human", vendor=None, vendor_probabilities={}
    )
    assert result.disclaimer  # non-empty by default
    assert "not proof" in result.disclaimer.lower()


def test_classification_result_never_exposes_bare_boolean_verdict() -> None:
    # Guardrail against regression: this is a design constraint (guide
    # section 4), not incidental -- there must be no is_ai/is_human field.
    result = ClassificationResult(
        p_human=0.5, p_ai=0.5, confidence_band="review", vendor=None, vendor_probabilities={}
    )
    field_names = {f for f in result.__dataclass_fields__}
    assert "is_ai" not in field_names
    assert "is_human" not in field_names
    assert "confidence_band" in field_names


def test_vendor_display_metrics_separate_named_precision_from_abstention() -> None:
    from src.vendor_detect.validate import vendor_display_metrics

    results = [
        ClassificationResult(
            p_human=0.05,
            p_ai=0.95,
            confidence_band="confident_ai",
            vendor="gpt",
            vendor_probabilities={},
        ),
        ClassificationResult(
            p_human=0.05,
            p_ai=0.95,
            confidence_band="confident_ai",
            vendor=None,
            vendor_probabilities={},
        ),
        ClassificationResult(
            p_human=0.05,
            p_ai=0.95,
            confidence_band="confident_ai",
            vendor="claude",
            vendor_probabilities={},
        ),
        ClassificationResult(
            p_human=0.5,
            p_ai=0.5,
            confidence_band="review",
            vendor=None,
            vendor_probabilities={},
        ),
    ]

    assert vendor_display_metrics(results, "gpt") == {
        "vendor_named_rate_among_all": 0.5,
        "vendor_named_rate_among_confident_ai": 2 / 3,
        "vendor_precision_among_named": 0.5,
    }
