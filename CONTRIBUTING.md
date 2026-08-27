# Contributing

Contributions are welcome, especially:

- Improvements to the TF-IDF + LUAR feature pipeline (`src/vendor_detect/features.py`).
- New independent validation corpora or eval scripts (`src/vendor_detect/validate.py`).
- Fixes to known upstream/environment gotchas (see the README and replication guide).
- Revisiting vendor attribution (currently disabled — see README) with a genuinely
  better-generalizing approach, backed by cross-source validation, not just a
  held-out split from the same corpus it trained on.

## Ground rules

- **No PR that only reports a held-out metric from the same corpus it trained
  on.** This project's whole design philosophy is "verify against an
  independent, out-of-distribution source before trusting a number" — see
  `docs/vendor_detector_replication_guide.md` section 6. Cross-source
  validation is required for any accuracy claim.
- **Never commit API keys, tokens, or trained model weights.** `.gitignore`
  already excludes `models/`, `data/`, and `.env` — keep it that way.
- Run `pytest` before opening a PR. The suite is pure-logic and needs no
  network access or model download.
- Keep the confidence-band / non-accusatory-disclaimer behavior intact in
  `src/vendor_detect/infer.py` and `src/detector_service.py` unless a PR is
  specifically about changing that design (open an issue to discuss first —
  it's a deliberate product decision, not an oversight).

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
```

## Reporting issues

Open a GitHub issue with:
- What you expected vs. what happened.
- Repro steps (a minimal script or command).
- Which corpus/model version you tested against, if accuracy-related.
