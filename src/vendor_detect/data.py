"""
HF-only data loaders for the GPT/Claude/Gemini/Human vendor detector.

See docs/vendor_detector_replication_guide.md for the full design rationale.
This module implements only the HF-only path (guide sections 2a and 2c):
real vendor text from LMArena/WildChat, and broadened human corpora. The
generation-dependent sections (2b essay-register AI, 2d synthetic mirroring)
are NOT implemented here -- they require calling GPT/Claude/Gemini directly,
which this environment cannot do. If those CSVs are ever produced elsewhere,
load_provided_csv() below is the intended ingestion point for them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterable, Iterator

import numpy as np

SEED = 1337
MAX_WORDS = 450
MIN_WORDS_DEFAULT = 150
MIN_WORDS_HUMAN = 200

_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class LabeledDoc:
    text: str
    label: str  # "human" | "gpt" | "claude" | "gemini"
    source: str  # dataset name, for provenance/debugging


def clean_and_truncate(text: str, *, max_words: int = MAX_WORDS) -> str:
    """Collapse whitespace, then keep only the first `max_words` words --
    the guide's exact preprocessing, applied identically to every source so
    no dataset gets a length advantage the classifier could shortcut on."""
    text = _WS_RE.sub(" ", text).strip()
    words = text.split(" ")
    if len(words) > max_words:
        text = " ".join(words[:max_words])
    return text


def word_count(text: str) -> int:
    return len(text.split())


def vendor_from_model_name(name: str) -> str | None:
    """Map an LMArena/WildChat model-name string to a vendor label via
    substring match, per the guide's exact rule. Returns None for models
    that aren't one of the three tracked vendors (e.g. open-weight models
    also present in LMArena) -- callers should drop those rows."""
    name = name.lower()
    if "gpt" in name:
        return "gpt"
    if "claude" in name:
        return "claude"
    if "gemini" in name or "bard" in name or "palm" in name:
        return "gemini"
    return None


def split_train_test(
    docs: list[LabeledDoc], *, seed: int = SEED, test_fraction: float = 0.2
) -> tuple[list[LabeledDoc], list[LabeledDoc]]:
    """Shuffle with the fixed seed, then the first `test_fraction` becomes
    test and the rest train -- the guide's exact splitting rule ("first 1/5
    -> test, rest -> train"), applied per-source so every pool contributes
    to both splits."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(docs))
    n_test = int(round(len(docs) * test_fraction))
    test_idx = set(order[:n_test].tolist())
    train, test = [], []
    for i, doc in enumerate(docs):
        (test if i in test_idx else train).append(doc)
    return train, test


def _parse_lmarena_response(raw: str) -> str | None:
    """`response_a`/`response_b` in lmarena-ai/arena-human-preference-55k
    are JSON-encoded strings representing a list of turns (usually one,
    sometimes several for multi-turn conversations) -- NOT plain text.
    Treating the raw field as text (an earlier bug in this module) leaves
    literal `["`/`"]` wrapper characters and `\\n` escape sequences baked
    into every document, which the TF-IDF view then latches onto as a
    trivial (and spurious) "AI" signal instead of real vendor style --
    this was the actual root cause of a held-out score that looked great
    but collapsed on genuinely independent data (WildChat), found via
    validate.py. Returns the turns joined by blank lines, or None if the
    field isn't parseable JSON (skip that row rather than guess)."""
    try:
        turns = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(turns, list) or not turns:
        return None
    return "\n\n".join(str(t) for t in turns if t)


def _iter_rows(
    dataset_name: str, *, config: str | None = None, split: str = "train", streaming: bool = True, limit: int | None = None
):
    from datasets import load_dataset

    args = [dataset_name] if config is None else [dataset_name, config]
    ds = load_dataset(*args, split=split, streaming=streaming)
    if limit is not None:
        ds = ds.take(limit)
    for row in ds:
        yield row


def load_lmarena_vendor_text(*, limit_rows: int | None = None, per_vendor_cap: int = 1800) -> list[LabeledDoc]:
    """Guide section 2a: real GPT/Claude/Gemini text from LMArena's human-
    preference dataset. Both response_a and response_b are candidate rows
    (each tagged with its own model), so one arena row can contribute up to
    two labeled docs. `limit_rows` caps how many raw arena rows are scanned
    (for a quick test run); `per_vendor_cap` caps the final per-class count
    so no vendor dominates (the guide's ~1800/vendor train target)."""
    docs: list[LabeledDoc] = []
    counts = {"gpt": 0, "claude": 0, "gemini": 0}

    for row in _iter_rows("lmarena-ai/arena-human-preference-55k", limit=limit_rows):
        if all(counts[v] >= per_vendor_cap for v in counts):
            break
        for side in ("a", "b"):
            model_name = row.get(f"model_{side}")
            raw_text = row.get(f"response_{side}")
            if not model_name or not raw_text:
                continue
            vendor = vendor_from_model_name(model_name)
            if vendor is None or counts[vendor] >= per_vendor_cap:
                continue
            text = _parse_lmarena_response(raw_text)
            if not text:
                continue
            cleaned = clean_and_truncate(text)
            if word_count(cleaned) < MIN_WORDS_DEFAULT:
                continue
            docs.append(LabeledDoc(text=cleaned, label=vendor, source="lmarena"))
            counts[vendor] += 1

    return docs


def load_wildchat_gpt(*, limit_rows: int | None = None, max_docs: int | None = None) -> list[LabeledDoc]:
    """Guide section 2a (cross-source): real GPT-3.5/GPT-4 conversations
    from WildChat, used as an INDEPENDENT test set (not trained on) to
    check the LMArena-trained model generalizes to a different data source
    -- see guide section 6. Only the assistant turn's text is used."""
    docs: list[LabeledDoc] = []
    for row in _iter_rows("allenai/WildChat-1M", limit=limit_rows):
        if max_docs is not None and len(docs) >= max_docs:
            break
        model_name = row.get("model")
        conversation = row.get("conversation")
        if not model_name or "gpt" not in model_name.lower() or not conversation:
            continue
        assistant_turns = [t["content"] for t in conversation if t.get("role") == "assistant" and t.get("content")]
        if not assistant_turns:
            continue
        text = clean_and_truncate(" ".join(assistant_turns))
        if word_count(text) < MIN_WORDS_DEFAULT:
            continue
        docs.append(LabeledDoc(text=text, label="gpt", source="wildchat"))
    return docs


# Guide section 2c: broadened human corpora, each (dataset name, split,
# text-field extractor, per-source doc cap). Extractors return None to skip
# a row (e.g. missing/short text).
def _essay_text(row: dict) -> str | None:
    return row.get("TEXT") or row.get("text") or row.get("essay")


def _fineweb_text(row: dict) -> str | None:
    return row.get("text")


def _ielts_text(row: dict) -> str | None:
    return row.get("essay") or row.get("text")


def _writingprompts_text(row: dict) -> str | None:
    return row.get("story") or row.get("text")


def _no_robots_text(row: dict) -> str | None:
    messages = row.get("messages")
    if not messages:
        return None
    for m in messages:
        if m.get("role") == "assistant":
            return m.get("content")
    return None


def _xsum_text(row: dict) -> str | None:
    return row.get("document")


_HUMAN_SOURCES = [
    ("qwedsacf/ivypanda-essays", "train", _essay_text),
    ("HuggingFaceFW/fineweb-edu", "train", _fineweb_text),
    ("chillies/ielts-writing-task2-essays", "train", _ielts_text),
    ("euclaise/writingprompts", "train", _writingprompts_text),
    ("HuggingFaceH4/no_robots", "train", _no_robots_text),
    ("EdinburghNLP/xsum", "train", _xsum_text),
]


def load_broadened_human(*, per_source_cap: int = 600, limit_rows_per_source: int | None = None) -> list[LabeledDoc]:
    """Guide section 2c: diverse real human writing across registers
    (academic essays, web prose, non-native English, fiction, plain
    responses, news) so the human class isn't just "web text" and doesn't
    false-positive on other registers."""
    docs: list[LabeledDoc] = []
    for dataset_name, split, extractor in _HUMAN_SOURCES:
        found = 0
        try:
            for row in _iter_rows(dataset_name, split=split, limit=limit_rows_per_source):
                if found >= per_source_cap:
                    break
                raw = extractor(row)
                if not raw:
                    continue
                text = clean_and_truncate(raw)
                if word_count(text) < MIN_WORDS_HUMAN:
                    continue
                docs.append(LabeledDoc(text=text, label="human", source=dataset_name))
                found += 1
        except Exception as e:  # noqa: BLE001 -- one bad/unavailable HF source shouldn't kill the whole load
            print(f"  [load_broadened_human] skipping {dataset_name}: {e}")
    return docs


def load_provided_csv(path: str, *, label_column: str = "label", text_column: str = "text") -> list[LabeledDoc]:
    """Ingestion point for guide sections 2b/2d if those CSVs are ever
    produced elsewhere (they require generating text from GPT/Claude/Gemini
    directly, which this environment cannot do -- see the guide's
    environment note). Expects a CSV with at least `text_column` and
    `label_column`, label values in {human, gpt, claude, gemini}."""
    import pandas as pd

    df = pd.read_csv(path)
    docs = []
    for _, row in df.iterrows():
        text = clean_and_truncate(str(row[text_column]))
        if word_count(text) < MIN_WORDS_DEFAULT:
            continue
        docs.append(LabeledDoc(text=text, label=str(row[label_column]).lower(), source=path))
    return docs
