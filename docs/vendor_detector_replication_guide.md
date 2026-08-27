# Replication Guide: GPT / Claude / Gemini / Human Detector

This is a prose blueprint for rebuilding the detector that reached, on **fully
independent held-out data**: detect-human **100%**, detect-AI **97%**, vendor
attribution **86%** (3-way, chance 33%). It is deliberately code-light — it tells
you *what* to build and *why*, not line-by-line how. Follow the reasoning; the
implementation is straightforward once the design is clear.

---

## ⚠️ Environment note: you have NO LLM API / gateway, only a GPU + internet

You cannot call GPT/Claude/Gemini to *generate* text. Two of the strongest
data levers in the reference build (essay-register generation §2b and synthetic
mirroring §2d) require generating text from those closed models — **you cannot
reproduce those stages yourself.** What you CAN do fully:

- **Download any HuggingFace dataset** (datasets library works from your GPU box).
  Your real GPT/Claude/Gemini text comes from public datasets that already
  contain labeled vendor outputs — no generation needed (§2a).
- **Download and run LUAR + train** the combo model on your GPU (§1).
- **Run the hard-negative FPR loop** — it only needs a human corpus from HF (§3).

For the generation-based levers (§2b, §2d), your options are: (a) **skip them** —
you still get a solid detector (~0.90 macro-F1) from public data alone; or
(b) have someone with model access generate those CSVs and hand you the files
(the DATA is portable even though the models aren't). This guide marks each
stage as **[HF-only ✓]** (you can do it) or **[needs generation ✗]** (you can't,
without provided data).

---

## 0. The single most important reframe

**Abandon the current repo's approach for this product.** Your `src/` is a
5-class OPEN-model stack (fine-tuned DeBERTa + per-family likelihood over
llama/qwen/mistral/gemma/human). It does **not** work for what people actually
want — GPT / Claude / Gemini — for two hard reasons:

1. **Closed models have no open weights.** Likelihood/perplexity scoring ("how
   surprised is model X by this text?") is impossible for GPT/Claude/Gemini. The
   entire likelihood pipeline is inapplicable.
2. **A fine-tuned DeBERTa collapses** on this task. Distinguishing vendor *style*
   (all fluent AI) is far subtler than human-vs-AI, and full fine-tuning drives
   the model to predict one class for everything (majority-class collapse,
   validation accuracy frozen at the largest class's share). This was confirmed
   repeatedly. Do not spend GPU on it.

So the task is **supervised text classification** on real vendor text, and the
winning model is a **classical, CPU-cheap** one (plus one frozen embedding
model). This is not a compromise — it beat every neural alternative tried.

---

## 1. The winning model (what to build)

A single classifier over four labels: `human, gpt, claude, gemini`. Its features
are the **concatenation of two views of the text**:

- **Word + character TF-IDF.** Word n-grams (1–2) plus character n-grams (2–5,
  word-boundary aware). The character n-grams are what capture each vendor's
  punctuation, spacing, and formatting tics — they were the single biggest lift
  (macro-F1 ~0.86 → ~0.90 on their own).
- **Frozen LUAR authorship embeddings.** LUAR (`rrivera1849/LUAR-MUD` on
  HuggingFace) is a frozen encoder trained with a contrastive *authorship*
  objective — its geometry is "who wrote this," topic-invariant. Encode each
  document to a single vector, L2-normalize it.

Concatenate the (sparse) TF-IDF vector with the (dense) LUAR vector — scale the
LUAR block up by ~3× so it isn't swamped — and train a **logistic regression**
(class-weight balanced) on top.

### 1a. EXACT 1:1 specification (every value to reproduce the model bit-for-bit)

**Classes (fixed order the logistic-regression outputs):** `claude, gemini, gpt,
human` (4 classes; alphabetical, which is sklearn's default from string labels).

**Feature view A — TF-IDF**, a scikit-learn `FeatureUnion` of two vectorizers,
each fit on the training texts:
- *word* vectorizer: `TfidfVectorizer(analyzer="word", ngram_range=(1,2),
  max_features=30000, sublinear_tf=True)` → 30,000 dims.
- *char* vectorizer: `TfidfVectorizer(analyzer="char_wb", ngram_range=(2,5),
  max_features=40000, sublinear_tf=True)` → 40,000 dims.
- All other TfidfVectorizer defaults (lowercase=True, l2 norm, min_df=1, etc.).
- TF-IDF block total = **70,000** sparse dims.

**Feature view B — LUAR embedding** (frozen, not fine-tuned):
- Model: `rrivera1849/LUAR-MUD`, loaded with `transformers.AutoModel` +
  `trust_remote_code=True` (needs the `einops` package).
- Tokenize each document: `max_length=512, truncation=True, padding=True`.
- LUAR expects an "episode" axis: pass `input_ids` and `attention_mask` shaped
  `[batch, n_docs=1, seq_len]` (unsqueeze a dim of size 1 at axis 1).
- The model output is one vector per document; flatten to `[batch, 512]`.
- **L2-normalize** each 512-dim vector (divide by its norm; guard zero norms).
- LUAR block = **512** dense dims.

**Combining the two views:**
- Multiply the (normalized) LUAR matrix by **3.0** (the up-weight scalar).
- `hstack` it after the TF-IDF sparse matrix → final feature width =
  70000 + 512 = **70,512** dims (as a CSR sparse matrix).

**Classifier head:** `sklearn.linear_model.LogisticRegression(C=10.0,
max_iter=6000, class_weight="balanced")` — multinomial by default; fit on the
combined 70,512-dim features. Coefficient matrix is `(4, 70512)`.

**Persisted artifact** (`luar_head.joblib`) is a dict with three objects:
`{"head": <the fitted LogisticRegression>, "which": "combo", "tfidf": <the fitted
FeatureUnion>}`. Inference = fit-time transform in the same order (TF-IDF
transform, LUAR encode ×3, hstack), then `head.predict_proba`. Nothing else is
stored — LUAR is re-loaded from HuggingFace at inference.

**Inference batch detail:** LUAR encodes in batches (batch size 32–64 is fine);
the batch size does not affect outputs (each doc encoded independently).

**Reference metrics for this exact config:** held-out split macro-F1 **0.932**;
fully-independent data human ~100% / AI ~97% / vendor ~86%. (Without the
generation-based data 2b/2d, same architecture, expect vendor ~0.80–0.82.)

### 1b. EXACT training-data composition (the other half of "1:1")

Global settings: random seed **1337** everywhere (shuffles + all splits).
Text preprocessing for every document, all sources: collapse whitespace, then
**truncate to the first 450 words**; keep only documents with **≥ ~150–200
words** (human-jsonl sources used a ≥200-word floor).

The training frame is the concatenation of these labeled pools, each split into
train/test where noted (an 80/20 split = "last fifth is test", by row index after
a seed-1337 shuffle):
- **Big-3 vendor chat** (from LMArena, §2a): balanced per vendor, capped ~1800
  per vendor for train, ~15% held out as test. Labels lowercased to
  `gpt/claude/gemini`.
- **Broadened human** (§2c): shuffled, **first 1/5 → test, rest → train**, label
  `human`.
- **Essay-register AI** (§2b, if available): shuffled, first 1/5 test, rest train.
- **Mirrored AI + their human seeds** (§2d, if available): each shuffled, first
  1/5 test, rest train (AI mirrors keep vendor labels; seeds are `human`).
- **Hard negatives** (§3, the mined pre-2022 human false positives): added to
  **train only**, **duplicated 2×** (upweighted) so the boundary actually moves.

Reference final TRAIN class counts (with all data incl. generation):
`human 3312, gpt 2045, claude 2017, gemini 1826`; held-out TEST ≈ 1883 rows.
`class_weight="balanced"` in the head handles the residual imbalance.

Note: the head sees only `(text, label)`. There is no per-vendor feature
engineering — the model discovers vendor style purely from the TF-IDF + LUAR
views of raw text.

**Critical finding: neither view wins alone; the combination does.**
- TF-IDF alone ≈ 0.90 macro-F1; LUAR alone ≈ 0.87 (it *loses* to TF-IDF on full
  data). The **combo ≈ 0.93** — style geometry and surface n-grams are
  complementary. Do not ship LUAR alone.

LUAR loading notes (the only real gotcha): it needs `trust_remote_code=True` and
the `einops` package; load it via the transformers `AutoModel` (not
SentenceTransformer, whose auto-dimension detection fails on LUAR's config), and
feed inputs in LUAR's "episode" shape (a documents-per-author axis of size 1),
then flatten the output. Encode on GPU — it's ~30× faster than CPU.

---

## 2. The data — this is where most of the quality came from

The model is only as good as the training corpus. Four data moves, in order of
impact:

### 2a. Real vendor text, same-source (confound control) — [HF-only ✓]
This is your PRIMARY source and needs no generation. Pull GPT/Claude/Gemini text
from **LMArena** (`lmarena-ai/arena-human-preference-55k`): it has `model_a` /
`model_b` names plus `response_a` / `response_b` text, so you get thousands of
real, labeled per-vendor responses directly. Because all models answer the *same*
prompts, sourcing all three from one dataset keeps topic/length balanced across
vendors — the classifier learns style, not which dataset a vendor came from.
Map the model-name strings to `gpt` / `claude` / `gemini` (substring match on
"gpt"/"claude"/"gemini"/"bard"/"palm"), keep long-form responses (~200–1500
words), balance the classes, and hold out a test split.
A useful second HF source for GPT specifically: **`allenai/WildChat-1M`**
(real GPT-3.5/GPT-4 conversations, `model` field labeled) — use it as an
independent cross-source GPT test set, and/or extra GPT training text. This is
chat-register text (see 2b for the essay-register gap).

### 2b. Essay-register AI (fixes the biggest false-negative) — [needs generation ✗]
Chat text alone makes the model read polished **AI essays as human** — a real
failure we hit (an Opus-written essay scored 0.87 human). The reference fix was
to **generate formal-essay AI text from each vendor** (varied topics ×
instructions × angles so no two prompts repeat) and fold them in as
`gpt/claude/gemini`. **You cannot generate this without model access.**
Fallbacks: (a) ask someone with API access to produce these essay CSVs and hand
you the files — the data is portable; (b) mine essay-register AI from public HF
"AI vs human essay" datasets if any cleanly label the vendor (most don't, so this
is weak); or (c) skip it and accept that very polished long-form AI essays sit
closer to the human boundary. The model still works well on chat-register and
mixed text without this.

### 2c. Broaden the human class — [HF-only ✓]
Fully doable from HuggingFace, no generation. A web-only human class
false-positives on other registers. Add **diverse real human writing** from
public datasets: academic/student essays (`qwedsacf/ivypanda-essays`), web prose
(`HuggingFaceFW/fineweb-edu`), non-native English (`chillies/ielts-writing-task2-
essays`), fiction (`euclaise/writingprompts`), plain responses
(`HuggingFaceH4/no_robots`), news (`EdinburghNLP/xsum`). This made human
detection robust across registers (95–99% on modern news, essays, student
writing, historical prose) with near-zero false positives, and it closed the
non-native-English bias.

### 2d. Synthetic MIRRORING (Pangram's technique — the key unlock for style) — [needs generation ✗]
This is the highest-value data trick, but it **requires generating text from each
vendor**, so you cannot do it without model access. If you can get the mirrored
CSVs from someone with API access, use them — it's what pushed vendor attribution
to 86% and fixed the polished-essay false negatives. Without them, expect vendor
attribution nearer ~0.80–0.82 (still well above chance). The mechanism, for when
you can get the data: for each human seed document, prompt each vendor to write
**a new piece matched on the same topic, length, and register**.
Now the *only* systematic difference between a human doc and its three AI mirrors
is the author — so the classifier is forced to learn **vendor style**, not the
topic/length/source shortcut. This fixed the polished-essay false negatives
(Opus SpaceX essay went from "human 0.87" to "confident AI, claude 0.94") and
pushed vendor attribution to 86%, with unseen-model AI-detection hitting 100%.

---

## 3. The active-learning FPR loop (drives human false positives toward zero) — [HF-only ✓]

Fully doable from HuggingFace — it only needs a human corpus, no generation.
Also from Pangram. After training:

1. Run the detector over a large **pre-2022 human corpus** (Project Gutenberg /
   PG-19, pre-2020 news, student essays — all definitely AI-free).
2. Collect every document the model does **not** confidently call human — these
   are your false positives (hard negatives).
3. Fold them back into the human training class (upweight ~2×) and retrain.
4. Re-run step 1 to measure improvement.

One round took the measured pre-2022 human false-positive rate from **5.3% to
0.0%** while holding overall accuracy. Re-run periodically on fresh human data.
Use a **pre-2022** corpus specifically so it can't be AI-contaminated.

---

## 4. The output layer — a FLAGGING TOOL, not a verdict machine

This is a design constraint, not a feature. The AI-detection literature
(Weber-Wulff, Liang, Sadasivan) is blunt: detectors are not reliable enough to
be sole evidence of misconduct, and false accusations against real students
(especially non-native writers) are an ethical hazard. So the inference wrapper
must:

- Output **calibrated probabilities** P(AI) and P(human) with a confidence band,
  never a bare "AI: YES/NO".
- Have an explicit **"review" (abstain) band** in the uncertain middle — text
  that isn't confidently human or confidently AI returns "requires human review".
- **Withhold the vendor name** unless attribution is both confident *and* clearly
  separated from the runner-up vendor (require a probability floor **and** a
  margin over the second-place vendor). This guards the closed-set failure where
  an unseen model's text gets confidently pinned to the wrong known vendor.
- Frame every output as evidence for a human reviewer, paired with process
  evidence (draft history, oral defense) — never a standalone judgment.

Report bucketed confidence (e.g. high / moderate / uncertain), mirroring how the
strongest commercial tools (GPTZero) present results.

---

## 5. Build order (checklist)

Your no-generation path (everything you can do yourself) is steps 1, 4–7:

1. **[✓]** Harvest LMArena vendor text (2a) + diverse human text (2c). Balance + split.
2. **[✗ needs generation]** Per-vendor essay-register AI (2b) — only if provided.
3. **[✗ needs generation]** Mirrored AI pairs (2d) — only if provided.
4. **[✓]** Train the TF-IDF ⊕ LUAR combo logistic regression (§1). Verify: combo
   beats each view alone. Expect ~0.90 macro-F1 HF-only, ~0.92–0.93 if the
   generated data (2b/2d) is included.
5. **[✓]** Run the hard-negative FPR loop once (§3); retrain. Verify FPR drops.
6. **[✓]** Wrap in the flagging layer (§4).
7. **[✓]** **Validate on FULLY INDEPENDENT data** (see §6) — non-negotiable.

**Bottom line for your environment:** with HF data only (no generation) you can
build the full combo model, run the FPR loop, and ship the flagging layer —
expect strong human/AI detection and vendor attribution around 0.80–0.82. To
reach the reference 0.86 vendor / fixed essay false-negatives you need the two
generated CSVs (2b, 2d) handed to you; the trained model and all code are yours
to run regardless.

---

## 6. Validation discipline (how you know it actually works)

A held-out split of the same pools can hide confounds. **Always also test on
data generated/collected separately from training:**

- **AI side [✓ HF-only]:** hold out an entire HF dataset you did NOT train on —
  e.g. train vendor text from LMArena, test GPT on **WildChat-1M**. If a
  LMArena-trained model still labels WildChat GPT as `gpt`, it learned vendor
  style, not dataset artifacts (in the reference build this cross-source GPT
  recall was ~0.87, matching in-source — strong evidence of generalization).
- **Human side [✓ HF-only]:** pull human text from *HF sources not used in
  training*, and **register-match it** (modern formal prose, not just old books)
  so you're testing human-vs-AI, not era/register. A prior version looked great
  only because it separated "old books vs modern essays" — the register-
  controlled retest (modern BBC news, student essays) is what proved detect-human
  is real.
- **Unseen models [✗ needs generation, optional]:** ideally test vendors NOT in
  your class set (DeepSeek, Grok) — they should still be detected as AI but have
  their vendor *withheld*. You can't generate these, but if provided, use them to
  tune the margin gate.

Reference independent-data numbers: human 100%, AI 97%, vendor 86% (with all
data incl. generated). HF-only realistic target: human ~97–100%, AI ~95%, vendor
~0.80–0.82.

---

## 7. Honest limitations (state these; don't paper over them)

- **Vendor attribution is advisory, not forensic.** ~86% on clean independent
  text, but it **collapses under paraphrasing** (correct-vendor ~0.98 → ~0.64
  after a single paraphrase round). AI-vs-human is far stickier under editing.
- **Unseen models** are caught as AI but still mis-vendored ~50% even with the
  margin gate — an inherent closed-set ceiling.
- **Ultra-neutral encyclopedic prose** (flat, date/fact-heavy) is the weakest
  register and can sit near the decision boundary.
- **Gemini** is frequently rate-limited on gateways → it tends to be
  under-sampled vs GPT/Claude; use retry/backoff and expect it to lag in volume.

---

## 8. Negative results — do NOT repeat these (already tested)

- **Fine-tuned DeBERTa** as the detector → majority-class collapse (§0).
- **Frozen *semantic* embeddings** (e.g. text-embedding-3-small) → they pull
  same-topic AI and human text together (wrong geometry); they lose to TF-IDF.
  (Frozen *authorship* embeddings like LUAR are different and do help — §1.)
- **Contrastive / normalized likelihood** features → didn't beat absolute; and
  moot for closed models anyway.
- **Larger Binoculars / bigger perplexity observers** → no gain at fixed FPR.
- **A centroid-based OOD gate in TF-IDF space** → too weak to separate unseen
  models (unseen AI looks like known AI). The margin-gate on vendor naming (§4)
  is the pragmatic substitute.

---

## 9. What you need in the environment

- Python packages: scikit-learn, scipy, pandas, numpy, joblib, datasets,
  transformers, torch, **einops**, sentence-transformers, huggingface_hub.
- A HuggingFace token (datasets + LUAR download) — this is all you need for the
  full no-generation path.
- Your GPU (for LUAR encoding during train/mine; CPU works but is far slower).
- No LLM API/gateway is required for the HF-only path. It's only needed to
  produce the two optional generated datasets (§2b essay-register AI, §2d
  mirrored pairs); if you get those CSV files from elsewhere, you never call a
  model yourself.

That's the whole system. The intelligence is almost entirely in the **data
design** (mirroring + broadened/hard-negative-mined classes) and the **combo
feature space** (surface n-grams + frozen authorship geometry) — not in a heavy
trained network.
