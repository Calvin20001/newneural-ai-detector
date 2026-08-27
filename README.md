# newneural-ai-detector

[![CI](https://github.com/Calvin20001/newneural-ai-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/Calvin20001/newneural-ai-detector/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A conservative, CPU-viable **AI-vs-human writing detector**.

This is the core detection module extracted from the larger NewNeural
project and released here as a standalone, open-source, MIT-licensed repo.
It is code-only: no trained model weights or training data are included
(see [Data & models](#data--models) below for why, and how to train your
own).

## How it works

The classifier combines two feature views that each catch different things,
fed into a single `LogisticRegression(C=10, class_weight="balanced")`:

- **TF-IDF**: word 1-2gram (30k features) + char_wb 2-5gram (40k features).
- **LUAR-MUD embeddings**: frozen 512-dim authorship-style embeddings
  (L2-normalized, 3x upweighted), via `rrivera1849/LUAR-MUD` on HuggingFace.

Neither view wins alone; the combination generalizes better across sources
than either does individually. Inference never emits a bare `AI: YES/NO`
verdict — every result carries a `confidence_band`
(`confident_human` / `confident_ai` / `review`) and a non-accusatory
disclaimer string, by design, to avoid overclaiming certainty a
classifier like this can't actually back up.

**Vendor attribution (guessing GPT vs. Claude vs. Gemini) is present in the
code but disabled by a floor/margin threshold that's mathematically
unreachable** (`VENDOR_PROBABILITY_FLOOR` / `VENDOR_MARGIN` in
`src/vendor_detect/infer.py`). That was a deliberate product decision
upstream: vendor attribution did not generalize well enough across new
datasets to ship. It's left in the code, disabled, rather than deleted, so
anyone who wants to pick that thread back up has the machinery already
there — see `docs/vendor_detector_replication_guide.md` for the full
background.

Full methodology, data sources, and replication steps:
[`docs/vendor_detector_replication_guide.md`](docs/vendor_detector_replication_guide.md)
— read it before training.

## Repo layout

```
src/vendor_detect/    # training, feature extraction, inference, evaluation
src/detector_service.py  # thin FastAPI HTTP wrapper around the classifier
tests/                # unit tests (no network/model download required)
deploy/               # Dockerfile + deps for running detector_service.py
docs/                 # replication guide
```

## Setup

Requires Python 3.10+ (uses `str | None`-style union syntax).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Training

```bash
python -m src.vendor_detect.train --output models/vendor_detect/luar_head.joblib \
    --luar-cache-dir models/vendor_detect/luar_cache
```

Optional hard-negative false-positive-rate reduction loop:

```bash
python -m src.vendor_detect.fpr_loop --model models/vendor_detect/luar_head.joblib \
    --output models/vendor_detect/hard_negatives.json
python -m src.vendor_detect.train --hard-negatives models/vendor_detect/hard_negatives.json \
    --output models/vendor_detect/luar_head.joblib
```

Always validate against an independent, out-of-distribution source before
trusting a held-out number from the same corpus you trained on
(`src/vendor_detect/validate.py`) — see the replication guide's section 6.

Runs on CPU. LUAR encoding is the slow step; reuse `--luar-cache-dir`
across retrains. Known upstream issue: LUAR-MUD's own remote code uses a
legacy `.type()` call that breaks on Apple Silicon's MPS backend, so
`LuarEncoder` deliberately falls back to CUDA-or-CPU and skips MPS.

## Running the HTTP service

```bash
export DETECTOR_MODEL_PATH=models/vendor_detect/luar_head.joblib
export DETECTOR_SERVICE_TOKEN=<your own long random secret>  # optional; omit to disable auth
python -m uvicorn src.detector_service:app --host 127.0.0.1 --port 8000
```

`POST /classify` with `{"texts": ["..."]}`, `Authorization: Bearer <token>`
if configured. See `deploy/Dockerfile` for a containerized deployment
(bring your own trained model — the Dockerfile expects one at
`models/vendor_detect/luar_head.joblib`).

## Tests

```bash
pytest
```

The test suite is pure-logic (preprocessing, splitting, the confidence-band
gate, the HTTP wrapper with the model mocked out) — no network access or
model download required.

## Data & models

This repo ships **code only**. Training data and trained weights are
deliberately excluded because some of the corpora used upstream carry
restrictive licenses (e.g. non-commercial or research-only terms) that
don't clear for redistribution here. `src/vendor_detect/data.py` and the
replication guide document exactly which public sources to pull from and
how — you train your own artifact from there.

## Contributing

Contributions welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and check
open issues labeled [`good first issue`](https://github.com/Calvin20001/newneural-ai-detector/labels/good%20first%20issue).
Please also read the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

MIT — see [LICENSE](LICENSE).
