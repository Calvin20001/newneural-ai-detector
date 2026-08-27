"""Train separate human-vs-AI and AI-vendor heads on the shared TF-IDF + LUAR features.

This is the first Phase 2 experiment. It deliberately writes a separate artifact and
does not replace the deployed four-class model until independent challenge-set results
show a real improvement.

Usage:
    python -m src.vendor_detect.train_hierarchical \
      --output models/vendor_detect/hierarchical.joblib
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, roc_auc_score

from src.vendor_detect.features import build_combo_features
from src.vendor_detect.train import (
    C_VALUE,
    MAX_ITER,
    apply_hard_negatives,
    build_dataset,
    class_counts,
)

AI_LABELS = {"gpt", "claude", "gemini"}


def train_hierarchical(train, test, *, device: str | None = None):
    combo = build_combo_features(device=device)
    train_texts = [doc.text for doc in train]
    test_texts = [doc.text for doc in test]

    x_train = combo.fit_transform(train_texts)
    x_test = combo.transform(test_texts)

    binary_train = ["ai" if doc.label in AI_LABELS else "human" for doc in train]
    binary_test = ["ai" if doc.label in AI_LABELS else "human" for doc in test]
    detector_head = LogisticRegression(
        C=C_VALUE,
        max_iter=MAX_ITER,
        class_weight="balanced",
    )
    detector_head.fit(x_train, binary_train)
    detector_predictions = detector_head.predict(x_test)
    detector_probabilities = detector_head.predict_proba(x_test)
    ai_index = list(detector_head.classes_).index("ai")

    ai_train_indexes = [index for index, doc in enumerate(train) if doc.label in AI_LABELS]
    ai_test_indexes = [index for index, doc in enumerate(test) if doc.label in AI_LABELS]
    vendor_head = LogisticRegression(
        C=C_VALUE,
        max_iter=MAX_ITER,
        class_weight="balanced",
    )
    vendor_head.fit(x_train[ai_train_indexes], [train[index].label for index in ai_train_indexes])
    vendor_predictions = vendor_head.predict(x_test[ai_test_indexes])
    vendor_labels = [test[index].label for index in ai_test_indexes]

    detector_auc = roc_auc_score(
        [1 if label == "ai" else 0 for label in binary_test],
        detector_probabilities[:, ai_index],
    )
    metrics = {
        "architecture": "hierarchical-v1",
        "detector": {
            "auroc": detector_auc,
            "macro_f1": f1_score(binary_test, detector_predictions, average="macro"),
            "classification_report": classification_report(
                binary_test, detector_predictions, output_dict=True
            ),
        },
        "vendor_on_true_ai": {
            "macro_f1": f1_score(vendor_labels, vendor_predictions, average="macro"),
            "classification_report": classification_report(
                vendor_labels, vendor_predictions, output_dict=True
            ),
            "n": len(vendor_labels),
        },
        "train_class_counts": class_counts(train),
        "test_class_counts": class_counts(test),
    }
    artifact = {
        "artifact_version": 2,
        "architecture": "hierarchical",
        "detector_head": detector_head,
        "vendor_head": vendor_head,
        "tfidf": combo.tfidf,
    }
    return artifact, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="models/vendor_detect/hierarchical.joblib")
    parser.add_argument(
        "--metrics-output",
        default="models/vendor_detect/hierarchical_metrics.json",
    )
    parser.add_argument("--lmarena-limit-rows", type=int, default=None)
    parser.add_argument("--per-vendor-cap", type=int, default=1800)
    parser.add_argument("--human-per-source-cap", type=int, default=600)
    parser.add_argument("--human-limit-rows-per-source", type=int, default=None)
    parser.add_argument("--extra-csv", action="append", default=[])
    parser.add_argument("--hard-negatives", default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    train, test = build_dataset(
        lmarena_limit_rows=args.lmarena_limit_rows,
        per_vendor_cap=args.per_vendor_cap,
        human_per_source_cap=args.human_per_source_cap,
        human_limit_rows_per_source=args.human_limit_rows_per_source,
        extra_csvs=args.extra_csv,
    )
    train = apply_hard_negatives(train, args.hard_negatives)
    artifact, metrics = train_hierarchical(train, test, device=args.device)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output)

    metrics_output = Path(args.metrics_output)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.write_text(json.dumps(metrics, indent=2, default=str))

    print(json.dumps(metrics, indent=2, default=str))
    print(f"Saved hierarchical artifact to {output}")


if __name__ == "__main__":
    main()
