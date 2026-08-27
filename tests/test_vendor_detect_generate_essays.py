"""Unit tests for src/vendor_detect/generate_essays.py -- only the
pure-logic pieces (prompt construction, dedup, post-processing). No
network calls, no API key, no cost."""

import csv

from src.vendor_detect.generate_essays import (
    VENDOR_MODELS,
    _write_dedup_csv,
    essay_prompt_pool,
    generate_essays_csv,
    mirror_prompt,
    postprocess,
    wants_no_temperature,
)


def test_essay_prompt_pool_size_and_uniqueness() -> None:
    prompts = essay_prompt_pool(seed=1337)
    assert len(prompts) == 4 * 20 * 12
    assert len(set(prompts)) == len(prompts)  # all unique


def test_essay_prompt_pool_deterministic_for_fixed_seed() -> None:
    a = essay_prompt_pool(seed=1337)
    b = essay_prompt_pool(seed=1337)
    assert a == b


def test_essay_prompt_pool_different_seeds_differ_in_order() -> None:
    a = essay_prompt_pool(seed=1337)
    b = essay_prompt_pool(seed=42)
    assert a != b
    assert set(a) == set(b)  # same underlying pool, different order


def test_mirror_prompt_uses_first_40_words_as_cue() -> None:
    seed_text = " ".join(f"word{i}" for i in range(100))
    prompt = mirror_prompt(seed_text)
    assert "word0 word1" in prompt
    assert "word39" in prompt
    assert "word50" not in prompt  # beyond the 40-word cue


def test_mirror_prompt_clamps_word_count_low() -> None:
    seed_text = " ".join(f"word{i}" for i in range(50))  # below 180
    prompt = mirror_prompt(seed_text)
    assert "about 180 words" in prompt


def test_mirror_prompt_clamps_word_count_high() -> None:
    seed_text = " ".join(f"word{i}" for i in range(600))  # above 450
    prompt = mirror_prompt(seed_text)
    assert "about 450 words" in prompt


def test_mirror_prompt_uses_actual_count_in_range() -> None:
    seed_text = " ".join(f"word{i}" for i in range(300))
    prompt = mirror_prompt(seed_text)
    assert "about 300 words" in prompt


def test_wants_no_temperature_matches_new_claude_models() -> None:
    assert wants_no_temperature("anthropic/claude-opus-4.5") is True
    assert wants_no_temperature("anthropic/claude-sonnet-4.6") is True


def test_wants_no_temperature_false_for_other_models() -> None:
    assert wants_no_temperature("anthropic/claude-opus-4") is False
    assert wants_no_temperature("openai/gpt-5") is False
    assert wants_no_temperature("google/gemini-2.5-pro") is False


def test_postprocess_collapses_whitespace_and_truncates() -> None:
    text = "word " * 500  # well above the 450-word cap
    result = postprocess(text)
    assert result is not None
    assert len(result.split()) == 450


def test_postprocess_rejects_short_text() -> None:
    text = "word " * 50  # below the 150-word floor
    assert postprocess(text) is None


def test_write_dedup_csv_drops_exact_duplicates(tmp_path) -> None:
    output_path = tmp_path / "out.csv"
    rows = [("same text", "gpt"), ("same text", "gpt"), ("different text", "claude")]
    _write_dedup_csv(output_path, rows)

    with output_path.open() as f:
        written = list(csv.reader(f))
    assert written[0] == ["text", "label"]
    assert len(written) == 3  # header + 2 unique rows


def test_vendor_models_covers_all_three_vendors() -> None:
    assert set(VENDOR_MODELS.keys()) == {"gpt", "claude", "gemini"}
    for vendor, models in VENDOR_MODELS.items():
        assert len(models) >= 1, f"{vendor} has no configured models"


def test_generate_essays_csv_vendors_filter_restricts_to_requested_vendor(tmp_path) -> None:
    # Dry run: no API calls, no cost -- exercises the vendors= filter added
    # for topping up a single vendor (e.g. gemini) without re-spending on
    # vendors that already have good data from a free source.
    output_path = tmp_path / "ai_essays.csv"
    generate_essays_csv(output_path, api_key=None, per_vendor=2, dry_run=True, vendors=["gemini"])

    with output_path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert {row["label"] for row in rows} == {"gemini"}
