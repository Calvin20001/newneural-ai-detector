"""Unit tests for src/vendor_detect/data.py -- only the pure-logic pieces
(no network calls, no HF downloads). See tests/test_vendor_detect_infer.py
for the flagging-wrapper gating-logic tests, also network-free."""

import json

from src.vendor_detect.data import (
    LabeledDoc,
    _parse_lmarena_response,
    clean_and_truncate,
    split_train_test,
    vendor_from_model_name,
    word_count,
)


def test_clean_and_truncate_collapses_whitespace() -> None:
    text = "hello    world\n\n  again"
    assert clean_and_truncate(text) == "hello world again"


def test_clean_and_truncate_truncates_to_max_words() -> None:
    text = " ".join(f"word{i}" for i in range(500))
    result = clean_and_truncate(text, max_words=450)
    assert word_count(result) == 450
    assert result.startswith("word0 word1")


def test_clean_and_truncate_leaves_short_text_untouched() -> None:
    text = "just a few words here"
    assert clean_and_truncate(text, max_words=450) == text


def test_clean_and_truncate_preserves_unicode_across_whitespace() -> None:
    text = "  café\u00a0東京\u3000مرحبا\n🌱  "
    result = clean_and_truncate(text, max_words=3)
    assert result == "café 東京 مرحبا"
    assert word_count(result) == 3


def test_vendor_from_model_name_matches_known_vendors() -> None:
    assert vendor_from_model_name("gpt-4-turbo") == "gpt"
    assert vendor_from_model_name("claude-3-opus") == "claude"
    assert vendor_from_model_name("gemini-1.5-pro") == "gemini"
    assert vendor_from_model_name("bard") == "gemini"
    assert vendor_from_model_name("palm-2") == "gemini"


def test_vendor_from_model_name_case_insensitive() -> None:
    assert vendor_from_model_name("GPT-4") == "gpt"
    assert vendor_from_model_name("Claude-3") == "claude"


def test_vendor_from_model_name_returns_none_for_unknown() -> None:
    assert vendor_from_model_name("llama-3-70b") is None
    assert vendor_from_model_name("mixtral-8x7b") is None


def _doc(i: int, label: str = "human") -> LabeledDoc:
    return LabeledDoc(text=f"doc {i}", label=label, source="test")


def test_split_train_test_empty_input() -> None:
    assert split_train_test([]) == ([], [])


def test_split_train_test_preserves_distinct_records_with_identical_text() -> None:
    # The split is by row, not by text. Do not lose either source or label.
    docs = [
        LabeledDoc(text="同じ文", label="human", source="first"),
        LabeledDoc(text="同じ文", label="gpt", source="second"),
    ]
    train, test = split_train_test(docs, seed=1337, test_fraction=0.5)
    assert len(train) == len(test) == 1
    assert train[0].text == test[0].text == "同じ文"
    assert {(d.source, d.label) for d in train + test} == {("first", "human"), ("second", "gpt")}


def test_split_train_test_respects_fraction() -> None:
    docs = [_doc(i) for i in range(100)]
    train, test = split_train_test(docs, seed=1337, test_fraction=0.2)
    assert len(test) == 20
    assert len(train) == 80
    assert len(train) + len(test) == len(docs)


def test_split_train_test_is_a_partition() -> None:
    docs = [_doc(i) for i in range(50)]
    train, test = split_train_test(docs, seed=1337)
    train_texts = {d.text for d in train}
    test_texts = {d.text for d in test}
    assert train_texts.isdisjoint(test_texts)
    assert train_texts | test_texts == {d.text for d in docs}


def test_split_train_test_deterministic_for_fixed_seed() -> None:
    docs = [_doc(i) for i in range(50)]
    train1, test1 = split_train_test(docs, seed=1337)
    train2, test2 = split_train_test(docs, seed=1337)
    assert [d.text for d in train1] == [d.text for d in train2]
    assert [d.text for d in test1] == [d.text for d in test2]


def test_split_train_test_different_seeds_differ() -> None:
    docs = [_doc(i) for i in range(50)]
    _, test_a = split_train_test(docs, seed=1337)
    _, test_b = split_train_test(docs, seed=42)
    assert [d.text for d in test_a] != [d.text for d in test_b]


# Regression tests for a real bug: lmarena-ai/arena-human-preference-55k's
# response_a/response_b fields are JSON-encoded strings representing a list
# of turns, not plain text. Treating the raw field as text left literal
# ["/"] wrapper characters and \n escape sequences baked into every LMArena
# training document -- discovered because it produced a held-out macro-F1
# of 0.93 that collapsed to 11.6% AI-detection recall on genuinely
# independent WildChat data (the TF-IDF view had latched onto the JSON
# artifacts as a spurious "AI" signal instead of real vendor style).
def test_parse_lmarena_response_single_turn() -> None:
    raw = json.dumps(["This is the actual response text."])
    assert _parse_lmarena_response(raw) == "This is the actual response text."


def test_parse_lmarena_response_strips_json_artifacts() -> None:
    raw = '["Line one.\\n\\nLine two."]'
    parsed = _parse_lmarena_response(raw)
    assert parsed is not None
    assert not parsed.startswith("[")
    assert not parsed.endswith("]")
    assert '\\n' not in parsed  # literal backslash-n should not survive as text


def test_parse_lmarena_response_joins_multi_turn() -> None:
    raw = json.dumps(["First turn.", "Second turn."])
    assert _parse_lmarena_response(raw) == "First turn.\n\nSecond turn."


def test_parse_lmarena_response_preserves_escaped_and_literal_unicode() -> None:
    turns = ["Привет!", "Olá 🌍"]
    for escaped in (True, False):
        raw = json.dumps(turns, ensure_ascii=escaped)
        assert _parse_lmarena_response(raw) == "Привет!\n\nOlá 🌍"


def test_parse_lmarena_response_returns_none_for_invalid_json() -> None:
    assert _parse_lmarena_response("not valid json") is None


def test_parse_lmarena_response_returns_none_for_empty_list() -> None:
    assert _parse_lmarena_response("[]") is None


def test_parse_lmarena_response_returns_none_for_non_list_json() -> None:
    assert _parse_lmarena_response('{"not": "a list"}') is None
