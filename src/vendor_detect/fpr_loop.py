"""
Hard-negative FPR reduction loop (guide section 3).

Run the trained detector over a large pre-2022 human corpus (definitely
AI-free -- Project Gutenberg / PG-19), collect every document it does NOT
confidently call human, and write them out as hard negatives to fold back
into the human training class (2x upweight, guide section 1b) on the next
training run via train.py --hard-negatives.

The guide reports one round took the measured pre-2022 human FPR from
5.3% to 0.0% while holding overall accuracy. Re-run periodically on fresh
human data; use a pre-2022 corpus specifically so it can't be
AI-contaminated.

Usage:
    python -m src.vendor_detect.fpr_loop \
        --model models/vendor_detect/luar_head.joblib \
        --output models/vendor_detect/hard_negatives.json
    # then:
    python -m src.vendor_detect.train --hard-negatives models/vendor_detect/hard_negatives.json ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from src.vendor_detect.data import clean_and_truncate, word_count, MIN_WORDS_HUMAN
from src.vendor_detect.infer import HUMAN_CONFIDENT_THRESHOLD, load_detector, predict_proba


def load_pre2022_human_corpus(*, limit: int | None = None) -> list[str]:
    """Project Gutenberg (public-domain, pre-2022 by construction) as the
    definitely-AI-free human corpus the guide specifies. Uses the same
    corpus loader already in this repo (src/data/gutenberg_authorship_corpus.py)
    rather than a new HF pull, since that loader already produces clean,
    real, pre-2022 human prose and is proven to work in this environment.

    Whole novels are NOT used as single documents: LUAR truncates at 512
    tokens anyway (wasting the rest of a novel), and a full novel isn't
    representative of a real submission-length document. Instead each
    novel is paragraph-chunked (reusing benchmark_style_profile.py's
    chunk_document, so paragraph boundaries -- not word count alone --
    decide where a chunk ends) into ~450-word passages before the guide's
    standard clean_and_truncate is applied per chunk."""
    from src.data.gutenberg_authorship_corpus import load_corpus
    from scripts.benchmark_style_profile import chunk_document
    from src.vendor_detect.data import MAX_WORDS

    docs = load_corpus()
    texts = []
    for doc in docs:
        for raw_chunk in chunk_document(doc, min_words=MIN_WORDS_HUMAN, max_words=MAX_WORDS):
            cleaned = clean_and_truncate(raw_chunk)
            if word_count(cleaned) >= MIN_WORDS_HUMAN:
                texts.append(cleaned)
            if limit is not None and len(texts) >= limit:
                return texts
    return texts


def find_hard_negatives(
    model_path: str,
    texts: list[str],
    *,
    human_confident_threshold: float = HUMAN_CONFIDENT_THRESHOLD,
    chunk_size: int = 1000,
    device: str | None = None,
) -> tuple[list[str], float]:
    """Returns (hard_negative_texts, measured_fpr). A "hard negative" is any
    text the model does NOT confidently call human (P(human) below the
    confident-human threshold used by the flagging wrapper, so this loop
    targets exactly the boundary the product actually uses).

    Scores in chunks rather than one document at a time: calling
    predict_proba per-document defeats LuarEncoder.encode's internal
    batching (it chunks at batch_size=32 internally) and re-pays Python/
    tokenizer call overhead per single-item call, which is dramatically
    slower at corpus scale (found while running this at full scale against
    ~10,500 Gutenberg passages) than transforming a chunk of documents at
    once and letting TF-IDF/LUAR batch internally as they already do."""
    artifact = load_detector(model_path, device=device)

    hard_negatives = []
    for start in range(0, len(texts), chunk_size):
        chunk = texts[start : start + chunk_size]
        probas = predict_proba(artifact, chunk)
        for text, proba in zip(chunk, probas):
            if proba.get("human", 0.0) < human_confident_threshold:
                hard_negatives.append(text)
        print(f"  scored {min(start + chunk_size, len(texts))}/{len(texts)}")

    fpr = len(hard_negatives) / len(texts) if texts else 0.0
    return hard_negatives, fpr


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="models/vendor_detect/luar_head.joblib")
    parser.add_argument("--output", default="models/vendor_detect/hard_negatives.json")
    parser.add_argument("--limit", type=int, default=None, help="cap corpus size for a quick run")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--device", default=None, help="cuda|cpu (mps unsupported by LUAR's own code)")
    args = parser.parse_args()

    print("Loading pre-2022 human corpus (Project Gutenberg)...")
    texts = load_pre2022_human_corpus(limit=args.limit)
    print(f"  {len(texts)} documents")

    print(f"Scoring against {args.model}...")
    hard_negatives, fpr = find_hard_negatives(
        args.model, texts, chunk_size=args.chunk_size, device=args.device
    )
    print(f"\nMeasured pre-2022 human FPR: {fpr:.1%} ({len(hard_negatives)}/{len(texts)} not confidently human)")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(hard_negatives, indent=2))
    print(f"Saved {len(hard_negatives)} hard negatives to {output_path}")
    print(
        f"\nNext step: retrain with --hard-negatives {output_path}, "
        "then re-run this script to confirm the FPR dropped."
    )


if __name__ == "__main__":
    main()
