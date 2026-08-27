"""
Independent-data validation (guide section 6). A held-out split of the
same training pools can hide confounds -- this script always also tests
on data collected separately from training, and reports the two sets of
numbers separately rather than blending them, per the guide's explicit
warning about a prior version that "looked great only because it
separated old books vs modern essays."

Two checks, both HF-only:
  - AI side: WildChat GPT (guide's designated cross-source test -- if a
    LMArena-trained model still labels WildChat GPT as `gpt`, it learned
    vendor style, not dataset artifacts).
  - Human side: register-matched human text from an HF source NOT among
    load_broadened_human's six training sources (ivypanda-essays,
    fineweb-edu, ielts-writing-task2-essays, writingprompts, no_robots,
    xsum). The default here (abisee/cnn_dailymail) is deliberately none
    of those -- pulling from a training source would silently re-fetch
    the same or overlapping rows the model was trained on (since
    _iter_rows streams from the start of a split every time), which
    defeats the entire point of this check. If you override
    --human-source, verify it is NOT one of the six above.

Usage:
    python -m src.vendor_detect.validate --model models/vendor_detect/luar_head.joblib
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.vendor_detect.data import load_wildchat_gpt
from src.vendor_detect.infer import ClassificationResult, classify_batch, load_detector


def vendor_display_metrics(results: list[ClassificationResult], expected_vendor: str) -> dict[str, float | None]:
    """Metrics for the product-facing vendor label.

    `vendor_recall_among_confident_ai` answers "of confidently-AI rows, how
    many got the right vendor label?" but it hides the abstention behavior of
    the display gate. These extra metrics answer the more product-relevant
    questions: how often a vendor name is shown, and how often shown names
    are correct.
    """
    n_confident_ai = sum(1 for r in results if r.confidence_band == "confident_ai")
    n_named = sum(1 for r in results if r.vendor is not None)
    n_correct_named = sum(1 for r in results if r.vendor == expected_vendor)
    return {
        "vendor_named_rate_among_all": n_named / len(results) if results else None,
        "vendor_named_rate_among_confident_ai": (n_named / n_confident_ai) if n_confident_ai else None,
        "vendor_precision_among_named": (n_correct_named / n_named) if n_named else None,
    }


def validate_wildchat_gpt(model_path: str, *, limit_rows: int | None, max_docs: int, device: str | None) -> dict:
    print("Loading WildChat GPT (independent cross-source AI test)...")
    docs = load_wildchat_gpt(limit_rows=limit_rows, max_docs=max_docs)
    print(f"  {len(docs)} documents")
    if not docs:
        return {"n": 0, "note": "no documents loaded, skipped"}

    artifact = load_detector(model_path, device=device)
    results = classify_batch(artifact, [d.text for d in docs])

    n = len(results)
    n_confident_ai = sum(1 for r in results if r.confidence_band == "confident_ai")
    n_correct_vendor = sum(1 for r in results if r.vendor == "gpt")
    n_review = sum(1 for r in results if r.confidence_band == "review")
    n_wrong_human = sum(1 for r in results if r.confidence_band == "confident_human")

    return {
        "n": n,
        "ai_detection_recall": n_confident_ai / n,
        "gpt_vendor_recall_among_confident_ai": (n_correct_vendor / n_confident_ai) if n_confident_ai else None,
        "review_band_rate": n_review / n,
        "false_human_rate": n_wrong_human / n,
    } | vendor_display_metrics(results, "gpt")


def validate_human_source(
    model_path: str, dataset_name: str, text_field: str, *, config: str | None, limit_rows: int, device: str | None
) -> dict:
    """Register-matched human validation against a specific HF source --
    pass one NOT used in training (guide section 6's "human text from HF
    sources not used in training, register-matched" requirement)."""
    from src.vendor_detect.data import _iter_rows, clean_and_truncate, word_count, MIN_WORDS_HUMAN

    print(f"Loading human validation source: {dataset_name}...")
    texts = []
    for row in _iter_rows(dataset_name, config=config, limit=limit_rows):
        raw = row.get(text_field)
        if not raw:
            continue
        text = clean_and_truncate(str(raw))
        if word_count(text) >= MIN_WORDS_HUMAN:
            texts.append(text)
    print(f"  {len(texts)} documents")
    if not texts:
        return {"n": 0, "note": "no documents loaded, skipped"}

    artifact = load_detector(model_path, device=device)
    results = classify_batch(artifact, texts)

    n = len(results)
    n_confident_human = sum(1 for r in results if r.confidence_band == "confident_human")
    n_false_ai = sum(1 for r in results if r.confidence_band == "confident_ai")
    n_review = sum(1 for r in results if r.confidence_band == "review")

    return {
        "n": n,
        "human_detection_recall": n_confident_human / n,
        "false_ai_rate": n_false_ai / n,
        "review_band_rate": n_review / n,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="models/vendor_detect/luar_head.joblib")
    parser.add_argument("--wildchat-limit-rows", type=int, default=None)
    parser.add_argument("--wildchat-max-docs", type=int, default=500)
    parser.add_argument(
        "--human-source",
        default="abisee/cnn_dailymail",
        help=(
            "HF dataset name for the human-side independent check. Must NOT be one of "
            "load_broadened_human's six training sources (ivypanda-essays, fineweb-edu, "
            "ielts-writing-task2-essays, writingprompts, no_robots, xsum) -- overlap "
            "with a training source defeats the point of this check."
        ),
    )
    parser.add_argument("--human-text-field", default="article")
    parser.add_argument("--human-config", default="3.0.0", help="HF dataset config name, if the source needs one")
    parser.add_argument("--human-limit-rows", type=int, default=500)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default="models/vendor_detect/validation_metrics.json")
    args = parser.parse_args()

    ai_metrics = validate_wildchat_gpt(
        args.model, limit_rows=args.wildchat_limit_rows, max_docs=args.wildchat_max_docs, device=args.device
    )
    print(f"\nWildChat GPT (independent AI-side): {json.dumps(ai_metrics, indent=2)}")

    human_metrics = validate_human_source(
        args.model,
        args.human_source,
        args.human_text_field,
        config=args.human_config,
        limit_rows=args.human_limit_rows,
        device=args.device,
    )
    print(f"\n{args.human_source} (independent human-side): {json.dumps(human_metrics, indent=2)}")

    print(
        "\nHonest read: these are cross-source numbers, not the held-out split from training.py. "
        "A model that only looks good on its own held-out split but degrades here has learned "
        "dataset artifacts, not the actual human-vs-AI / vendor-style signal (guide section 6)."
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"wildchat_ai_side": ai_metrics, "human_side": human_metrics}, indent=2))
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
