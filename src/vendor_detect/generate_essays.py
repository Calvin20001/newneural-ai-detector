"""
Generate the two AI-essay CSVs guide section 2b/2d needs (see
docs/generate_missing_ai_essay_data_tutorial.md, saved alongside this
file's companion doc for the full rationale) -- the ONLY part of the
replication guide this environment can't get from HuggingFace, since it
requires calling GPT/Claude/Gemini directly.

Costs real money (~$2-20 for the full run, per the tutorial) and requires
an API key. Never pass the key on the command line or paste it into a
chat transcript -- set it as an environment variable in your own shell:

    export OPENROUTER_API_KEY=...   # https://openrouter.ai

Usage:
    # Dry run: exercises prompt cycling + post-processing with a canned
    # fake response, no API calls, no cost -- verifies the pipeline works
    # before spending anything.
    python -m src.vendor_detect.generate_essays --dry-run

    # Real run (costs money, requires OPENROUTER_API_KEY):
    python -m src.vendor_detect.generate_essays \
        --output-dir data/vendor_detect_generated \
        --per-vendor-essays 250 \
        --per-vendor-mirrors 150 \
        --human-seeds-csv path/to/human_seeds.csv   # for mirrored_ai.csv, see --help

Then fold the outputs into training:
    python -m src.vendor_detect.train --extra-csv data/vendor_detect_generated/ai_essays.csv \
        --extra-csv data/vendor_detect_generated/mirrored_ai.csv ...
"""

from __future__ import annotations

import argparse
import csv
import itertools
import random
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from src.vendor_detect.data import clean_and_truncate, word_count, MIN_WORDS_DEFAULT

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Guide-tutorial section 3: current flagship per vendor, as of when this was
# written. Model availability/naming on OpenRouter changes over time --
# verify these still resolve before a real (paying) run; update if not.
VENDOR_MODELS: dict[str, list[str]] = {
    "gpt": ["openai/gpt-5", "openai/gpt-4.1"],
    "claude": ["anthropic/claude-opus-4", "anthropic/claude-sonnet-4"],
    "gemini": ["google/gemini-2.5-pro"],
}

# Claude 4.5+ rejects an explicit temperature param (tutorial section 3's
# gotcha). Matched by substring against the model id.
_NO_TEMPERATURE_SUBSTRINGS = ("opus-4.5", "sonnet-4.6")


# The tutorial's own recommendation (~1100) is too low for reasoning models
# (confirmed live: google/gemini-2.5-pro returned finish_reason="length"
# with only 269 chars of actual content -- its ~1500-char internal
# reasoning trace ate almost the entire 1100-token budget first, since
# OpenRouter counts reasoning tokens against the same max_tokens cap as
# the visible completion). This isn't a rate-limit or a flaky response --
# it was 100% reproducible across 6 consecutive attempts before being
# root-caused via a one-off diagnostic call. Raised well above what a
# ~500-700-word essay alone needs (roughly 700-1000 tokens) to leave
# headroom for a reasoning model's internal trace too. This does NOT cost
# more for non-reasoning models (GPT/Claude, which finished fine under the
# old 1100 cap) -- max_tokens is a ceiling, not a target; you're billed for
# tokens actually generated, and a model that's done generating just stops.
MAX_TOKENS = 3000
TEMPERATURE = 0.9
MAX_RETRIES = 5

# Tutorial section 4: 4 instruction templates x 20 topics x 12 angles.
_ESSAY_TEMPLATES = [
    "Write a well-structured five-paragraph analytical essay about {t}. Use a clear thesis and formal academic prose. Do not include a title or headers.",
    "Compose a thoughtful expository essay on {t}. Write in continuous paragraphs, formal register, roughly 500-700 words. No headings, no bullet points.",
    "Write an argumentative essay about {t}, presenting evidence and addressing a counterargument. Formal essay prose only; no title.",
    "Produce a reflective, well-organized essay discussing {t}. Academic tone, flowing paragraphs, about 600 words. Do not use section headers or lists.",
]

_TOPICS = [
    "the causes and consequences of the French Revolution",
    "how photosynthesis sustains life on Earth",
    "the significance of the Harlem Renaissance",
    "the ethics of artificial intelligence in healthcare",
    "the economic impact of the printing press",
    "the role of ocean currents in regulating climate",
    "the legacy of the Roman road network",
    "whether free will is compatible with determinism",
    "the influence of jazz on twentieth-century American culture",
    "the geopolitical importance of the Suez Canal",
    "the biology of how vaccines train the immune system",
    "the reasons behind the fall of the Western Roman Empire",
    "the moral arguments for and against capital punishment",
    "the impact of the transcontinental railroad on the United States",
    "how plate tectonics shape the surface of the planet",
    "the enduring relevance of Shakespeare's tragedies",
    "the environmental trade-offs of nuclear energy",
    "the social effects of the Industrial Revolution on families",
    "the scientific method as a way of knowing",
    "the cultural exchange along the Silk Road",
]

_ANGLES = [
    "focusing on causes",
    "focusing on long-term consequences",
    "from an economic perspective",
    "from a social perspective",
    "emphasizing key individuals",
    "emphasizing broader structural forces",
    "with attention to primary evidence",
    "weighing competing interpretations",
    "for a general educated audience",
    "as a rigorous academic analysis",
    "highlighting an underappreciated aspect",
    "connecting it to the present day",
]

_MIRROR_TEMPLATE = (
    'Write a piece of about {n} words in the same style and on the same topic as this '
    'opening, but as your own original text (do not copy it): "{cue}...". Match the '
    "register and length. Return only the text."
)


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    vendor: str
    model: str


def essay_prompt_pool(seed: int = 1337) -> list[str]:
    """Guide-tutorial section 4: 4 x 20 x 12 = 960 unique combinations,
    shuffled deterministically so repeated runs (e.g. resuming after a
    partial failure) draw prompts in the same order."""
    combos = list(itertools.product(_ESSAY_TEMPLATES, _TOPICS, _ANGLES))
    prompts = [template.format(t=f"{topic}, {angle}") for template, topic, angle in combos]
    random.Random(seed).shuffle(prompts)
    return prompts


def mirror_prompt(seed_text: str) -> str:
    """Guide-tutorial section 5: cue = first ~40 words of the seed,
    n = seed's word count clamped to [180, 450]."""
    words = seed_text.split()
    cue = " ".join(words[:40])
    n = max(180, min(450, len(words)))
    return _MIRROR_TEMPLATE.format(n=n, cue=cue)


def wants_no_temperature(model: str) -> bool:
    return any(s in model for s in _NO_TEMPERATURE_SUBSTRINGS)


def call_openrouter(api_key: str, model: str, prompt: str) -> str | None:
    """One generation call with retry/backoff on 429/5xx (tutorial section
    3). Returns None (skip, don't raise) if all retries are exhausted --
    a single failed generation shouldn't kill a long-running batch."""
    payload: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
    }
    if not wants_no_temperature(model):
        payload["temperature"] = TEMPERATURE

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(
                OPENROUTER_URL,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=120,
            )
        except requests.RequestException as e:
            print(f"    request error (attempt {attempt + 1}/{MAX_RETRIES}): {e}")
            time.sleep(2**attempt)
            continue

        if resp.status_code == 200:
            data = resp.json()
            try:
                return data["choices"][0]["message"]["content"]
            except (KeyError, IndexError):
                print(f"    unexpected response shape: {data}")
                return None
        if resp.status_code in (429, 500, 502, 503, 504):
            wait = 2**attempt
            print(f"    HTTP {resp.status_code}, retrying in {wait}s (attempt {attempt + 1}/{MAX_RETRIES})")
            time.sleep(wait)
            continue
        print(f"    HTTP {resp.status_code}, not retrying: {resp.text[:300]}")
        return None

    print(f"    exhausted {MAX_RETRIES} retries, skipping this generation")
    return None


def postprocess(text: str) -> str | None:
    """Tutorial section 6: whitespace collapse + 450-word truncate (both
    already exactly what clean_and_truncate does) + 150-word floor."""
    cleaned = clean_and_truncate(text)
    if word_count(cleaned) < MIN_WORDS_DEFAULT:
        return None
    return cleaned


def _fake_response_for_dry_run(prompt: str, model: str) -> str:
    """Deterministic canned text so --dry-run exercises prompt cycling,
    the API-call/retry code path shape, and postprocess()/CSV writing
    without any network call or cost. Varies by (prompt, model) so the
    dry run realistically simulates a live run: every vendor is
    deliberately sent the SAME prompts (matching the main guide's
    confound-control design for LMArena, section 2a), so in a live run
    the vendors' outputs differ because different underlying models wrote
    them, not because the prompts differed. Varying only by prompt (an
    earlier version of this function) made every vendor's fake response
    identical for a shared prompt, so dedup silently dropped every vendor
    but the first -- caught by actually inspecting dry-run CSV output,
    not just checking it printed the expected log lines."""
    filler = f"This is placeholder text number {abs(hash((prompt, model))) % 100000} for pipeline validation. "
    return (filler * 40).strip()


def generate_essays_csv(
    output_path: Path,
    *,
    api_key: str | None,
    per_vendor: int,
    dry_run: bool,
    seed: int = 1337,
    progress_every: int = 25,
    vendors: list[str] | None = None,
) -> None:
    """`progress_every` prints a coarse "PROGRESS: ..." milestone line
    whenever `kept` crosses a multiple of it, distinct from the per-item
    line above it -- for a large run (hundreds of generations per vendor)
    the per-item lines are still useful in the raw log file, but far too
    granular for anything watching this run's stdout for high-level
    status (e.g. a chat-surfaced log tail).

    ``vendors``, if given, restricts generation to a subset of
    VENDOR_MODELS' keys (e.g. ["gemini"]) -- for topping up a single
    vendor's coverage without re-spending on vendors that already have
    good data from a free source (see README's essay-register section)."""
    rows: list[tuple[str, str]] = []
    prompts = essay_prompt_pool(seed=seed)

    selected_vendors = {v: VENDOR_MODELS[v] for v in vendors} if vendors is not None else VENDOR_MODELS
    for vendor, models in selected_vendors.items():
        kept = 0
        prompt_iter = iter(prompts)
        model_cycle = itertools.cycle(models)
        while kept < per_vendor:
            try:
                prompt = next(prompt_iter)
            except StopIteration:
                print(f"  [WARN] {vendor}: ran out of unique prompts at {kept}/{per_vendor} kept")
                break
            model = next(model_cycle)
            print(f"  {vendor} ({kept + 1}/{per_vendor}) via {model}: {prompt[:70]}...")
            raw = _fake_response_for_dry_run(prompt, model) if dry_run else call_openrouter(api_key, model, prompt)
            if raw is None:
                continue
            cleaned = postprocess(raw)
            if cleaned is None:
                continue
            rows.append((cleaned, vendor))
            kept += 1
            if kept % progress_every == 0 or kept == per_vendor:
                print(f"PROGRESS: ai_essays {vendor} {kept}/{per_vendor} kept")

    _write_dedup_csv(output_path, rows)


def generate_mirrored_csv(
    output_path: Path,
    human_seeds: list[str],
    *,
    api_key: str | None,
    per_vendor: int,
    dry_run: bool,
    progress_every: int = 25,
    vendors: list[str] | None = None,
) -> None:
    rows: list[tuple[str, str]] = []
    seeds = human_seeds[: max(per_vendor, len(human_seeds))]

    selected_vendors = {v: VENDOR_MODELS[v] for v in vendors} if vendors is not None else VENDOR_MODELS
    for vendor, models in selected_vendors.items():
        kept = 0
        model_cycle = itertools.cycle(models)
        for seed_text in seeds:
            if kept >= per_vendor:
                break
            prompt = mirror_prompt(seed_text)
            model = next(model_cycle)
            print(f"  {vendor} mirror ({kept + 1}/{per_vendor}) via {model}")
            raw = _fake_response_for_dry_run(prompt, model) if dry_run else call_openrouter(api_key, model, prompt)
            if raw is None:
                continue
            cleaned = postprocess(raw)
            if cleaned is None:
                continue
            rows.append((cleaned, vendor))
            kept += 1
            if kept % progress_every == 0 or kept == per_vendor:
                print(f"PROGRESS: mirrored_ai {vendor} {kept}/{per_vendor} kept")

    _write_dedup_csv(output_path, rows)


def _write_dedup_csv(output_path: Path, rows: list[tuple[str, str]]) -> None:
    seen: set[str] = set()
    deduped = []
    for text, label in rows:
        if text in seen:
            continue
        seen.add(text)
        deduped.append((text, label))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(deduped)
    print(f"  wrote {len(deduped)} rows ({len(rows) - len(deduped)} duplicates dropped) to {output_path}")


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default="data/vendor_detect_generated")
    parser.add_argument("--per-vendor-essays", type=int, default=250)
    parser.add_argument("--per-vendor-mirrors", type=int, default=150)
    parser.add_argument(
        "--human-seeds-csv",
        default=None,
        help="CSV with a 'text' column of human seed documents for mirrored_ai.csv (skip mirroring if omitted)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="No API calls, no cost -- exercises prompt cycling and CSV writing with canned text",
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--vendors",
        default=None,
        help="Comma-separated subset of vendors to generate (e.g. 'gemini'). Default: all of gpt,claude,gemini.",
    )
    args = parser.parse_args()
    vendors = [v.strip() for v in args.vendors.split(",")] if args.vendors else None
    if vendors:
        unknown = [v for v in vendors if v not in VENDOR_MODELS]
        if unknown:
            raise SystemExit(f"Unknown vendor(s) {unknown}; choices are {list(VENDOR_MODELS)}")

    api_key = None
    if not args.dry_run:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise SystemExit(
                "OPENROUTER_API_KEY is not set. Set it in your own shell (never pass it as a CLI arg or "
                "paste it anywhere it could be logged): export OPENROUTER_API_KEY=...\n"
                "Or pass --dry-run to test the pipeline without any API calls or cost."
            )

    output_dir = Path(args.output_dir)

    print(f"Generating ai_essays.csv ({'DRY RUN' if args.dry_run else 'LIVE, costs money'})...")
    generate_essays_csv(
        output_dir / "ai_essays.csv",
        api_key=api_key,
        per_vendor=args.per_vendor_essays,
        dry_run=args.dry_run,
        seed=args.seed,
        vendors=vendors,
    )

    if args.human_seeds_csv:
        print(f"\nLoading human seeds from {args.human_seeds_csv}...")
        with open(args.human_seeds_csv) as f:
            reader = csv.DictReader(f)
            seeds = [row["text"] for row in reader if row.get("text")]
        print(f"  {len(seeds)} seeds loaded")

        print(f"\nGenerating mirrored_ai.csv ({'DRY RUN' if args.dry_run else 'LIVE, costs money'})...")
        generate_mirrored_csv(
            output_dir / "mirrored_ai.csv",
            seeds,
            api_key=api_key,
            per_vendor=args.per_vendor_mirrors,
            dry_run=args.dry_run,
            vendors=vendors,
        )
    else:
        print("\nNo --human-seeds-csv given, skipping mirrored_ai.csv.")

    print(
        f"\nNext step: fold into training with\n"
        f"  python -m src.vendor_detect.train --extra-csv {output_dir}/ai_essays.csv"
        + (f" --extra-csv {output_dir}/mirrored_ai.csv" if args.human_seeds_csv else "")
        + " ..."
    )


if __name__ == "__main__":
    main()
