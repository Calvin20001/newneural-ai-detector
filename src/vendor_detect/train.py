"""
Train the TF-IDF + LUAR combo classifier (guide section 1).

Usage:
    python -m src.vendor_detect.train --output models/vendor_detect/luar_head.joblib

HF-only path: no generation-dependent data (guide sections 2b/2d) is used
unless --extra-csv is passed pointing at externally-provided CSVs (see
data.load_provided_csv). Expect ~0.90 macro-F1 on held-out data without
those, per the guide's own stated bottom line.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

from src.vendor_detect.data import (
    LabeledDoc,
    load_broadened_human,
    load_lmarena_vendor_text,
    load_provided_csv,
    split_train_test,
)
from src.vendor_detect.features import build_combo_features

C_VALUE = 10.0
MAX_ITER = 6000


def build_dataset(
    *,
    lmarena_limit_rows: int | None,
    per_vendor_cap: int,
    human_per_source_cap: int,
    human_limit_rows_per_source: int | None,
    extra_csvs: list[str],
) -> tuple[list[LabeledDoc], list[LabeledDoc]]:
    """Loads every HF-only source, splits each independently (guide's
    "first 1/5 -> test, rest -> train", applied per-pool), then
    concatenates. Extra CSVs (guide sections 2b/2d, if externally
    provided) get the same per-pool split treatment."""
    train: list[LabeledDoc] = []
    test: list[LabeledDoc] = []

    print("Loading LMArena vendor text (2a)...")
    vendor_docs = load_lmarena_vendor_text(limit_rows=lmarena_limit_rows, per_vendor_cap=per_vendor_cap)
    print(f"  {len(vendor_docs)} vendor docs loaded")
    v_train, v_test = split_train_test(vendor_docs)
    train += v_train
    test += v_test

    print("Loading broadened human corpora (2c)...")
    human_docs = load_broadened_human(
        per_source_cap=human_per_source_cap, limit_rows_per_source=human_limit_rows_per_source
    )
    print(f"  {len(human_docs)} human docs loaded")
    h_train, h_test = split_train_test(human_docs)
    train += h_train
    test += h_test

    for csv_path in extra_csvs:
        print(f"Loading provided CSV: {csv_path}")
        extra_docs = load_provided_csv(csv_path)
        print(f"  {len(extra_docs)} docs loaded")
        e_train, e_test = split_train_test(extra_docs)
        train += e_train
        test += e_test

    return train, test


def class_counts(docs: list[LabeledDoc]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for d in docs:
        counts[d.label] = counts.get(d.label, 0) + 1
    return counts


def apply_hard_negatives(train: list[LabeledDoc], hard_negatives_path: str | None, upweight: int = 2) -> list[LabeledDoc]:
    """Guide section 3: mined pre-2022 human false positives, added to
    train only, duplicated `upweight` times. Expects a JSON file: a list
    of raw text strings (see fpr_loop.py, which produces this file)."""
    if not hard_negatives_path:
        return train
    path = Path(hard_negatives_path)
    if not path.exists():
        print(f"  [apply_hard_negatives] {hard_negatives_path} not found, skipping")
        return train
    texts = json.loads(path.read_text())
    hard_docs = [LabeledDoc(text=t, label="human", source="hard_negative") for t in texts]
    print(f"  Adding {len(hard_docs)} hard-negative human docs, upweighted {upweight}x")
    return train + hard_docs * upweight


def train_model(
    train: list[LabeledDoc], test: list[LabeledDoc], *, device: str | None = None, luar_cache_dir: str | None = None
) -> tuple[dict, dict]:
    """Returns (artifact_dict, metrics_dict). artifact_dict is exactly the
    guide's persisted shape: {"head", "which", "tfidf"} -- LUAR itself is
    NOT persisted, it's re-loaded from HuggingFace at inference time."""
    combo = build_combo_features(device=device, luar_cache_dir=luar_cache_dir)

    train_texts = [d.text for d in train]
    train_labels = [d.label for d in train]
    test_texts = [d.text for d in test]
    test_labels = [d.label for d in test]

    print(f"Fitting combo features on {len(train_texts)} training docs...")
    t0 = time.time()
    X_train = combo.fit_transform(train_texts)
    print(f"  train feature matrix: {X_train.shape}, {time.time() - t0:.1f}s")

    print(f"Transforming {len(test_texts)} test docs...")
    t0 = time.time()
    X_test = combo.transform(test_texts)
    print(f"  test feature matrix: {X_test.shape}, {time.time() - t0:.1f}s")

    print(f"Training LogisticRegression(C={C_VALUE}, max_iter={MAX_ITER}, class_weight='balanced')...")
    t0 = time.time()
    head = LogisticRegression(C=C_VALUE, max_iter=MAX_ITER, class_weight="balanced")
    head.fit(X_train, train_labels)
    print(f"  fit in {time.time() - t0:.1f}s")

    preds = head.predict(X_test)
    macro_f1 = f1_score(test_labels, preds, average="macro")
    report = classification_report(test_labels, preds, output_dict=True)
    print(f"\nHeld-out macro-F1: {macro_f1:.4f}")
    print(classification_report(test_labels, preds))

    artifact = {"head": head, "which": "combo", "tfidf": combo.tfidf}
    metrics = {
        "macro_f1": macro_f1,
        "classification_report": report,
        "train_class_counts": class_counts(train),
        "test_class_counts": class_counts(test),
        "n_train": len(train),
        "n_test": len(test),
    }
    return artifact, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default="models/vendor_detect/luar_head.joblib")
    parser.add_argument("--metrics-output", default="models/vendor_detect/train_metrics.json")
    parser.add_argument("--lmarena-limit-rows", type=int, default=None, help="cap raw arena rows scanned")
    parser.add_argument("--per-vendor-cap", type=int, default=1800)
    parser.add_argument("--human-per-source-cap", type=int, default=600)
    parser.add_argument("--human-limit-rows-per-source", type=int, default=None)
    parser.add_argument("--extra-csv", action="append", default=[], help="path to a provided 2b/2d CSV (repeatable)")
    parser.add_argument("--hard-negatives", default=None, help="path to hard_negatives.json from fpr_loop.py")
    parser.add_argument("--device", default=None, help="cuda|cpu (mps unsupported by LUAR's own code, see features.py)")
    parser.add_argument(
        "--luar-cache-dir",
        default=None,
        help="optional directory for content-addressed LUAR .npy embeddings; useful for repeated retrains",
    )
    args = parser.parse_args()

    train, test = build_dataset(
        lmarena_limit_rows=args.lmarena_limit_rows,
        per_vendor_cap=args.per_vendor_cap,
        human_per_source_cap=args.human_per_source_cap,
        human_limit_rows_per_source=args.human_limit_rows_per_source,
        extra_csvs=args.extra_csv,
    )
    train = apply_hard_negatives(train, args.hard_negatives)

    print(f"\nFinal train class counts: {class_counts(train)}")
    print(f"Final test class counts: {class_counts(test)}\n")

    artifact, metrics = train_model(train, test, device=args.device, luar_cache_dir=args.luar_cache_dir)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path)
    print(f"\nSaved model to {output_path}")

    metrics_path = Path(args.metrics_output)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2, default=str))
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
