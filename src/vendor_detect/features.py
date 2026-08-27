"""
Feature extraction for the GPT/Claude/Gemini/Human vendor detector: the
TF-IDF + frozen LUAR-embedding "combo" feature space (guide section 1a).

Neither view wins alone (TF-IDF ~0.90 macro-F1, LUAR ~0.87); the
concatenation reaches ~0.93 -- style geometry and surface n-grams are
complementary. Do not ship LUAR alone (guide section 1a, "critical
finding").
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

LUAR_MODEL_NAME = "rrivera1849/LUAR-MUD"
LUAR_DIM = 512
LUAR_UPWEIGHT = 3.0
LUAR_MAX_LENGTH = 512

# Guide section 1a, exact TF-IDF spec.
WORD_NGRAM_RANGE = (1, 2)
WORD_MAX_FEATURES = 30_000
CHAR_NGRAM_RANGE = (2, 5)
CHAR_MAX_FEATURES = 40_000
LUAR_CACHE_VERSION = "luar-mud-v1"


def build_tfidf_union() -> FeatureUnion:
    """Word(1,2)/30k + char_wb(2,5)/40k TF-IDF, exactly per the guide.
    All other TfidfVectorizer params left at sklearn defaults (lowercase,
    l2 norm, min_df=1, etc.) as the guide specifies."""
    word_vec = TfidfVectorizer(
        analyzer="word", ngram_range=WORD_NGRAM_RANGE, max_features=WORD_MAX_FEATURES, sublinear_tf=True
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=CHAR_NGRAM_RANGE, max_features=CHAR_MAX_FEATURES, sublinear_tf=True
    )
    return FeatureUnion([("word", word_vec), ("char", char_vec)])


class LuarEncoder:
    """Frozen LUAR-MUD authorship embedding encoder. Loaded via AutoModel
    (not SentenceTransformer, whose auto-dimension detection fails on
    LUAR's config -- guide section 1a) with trust_remote_code=True.

    LUAR expects an "episode" axis (a documents-per-author dimension) --
    we treat every document as its own single-document episode, i.e. an
    unsqueezed size-1 axis at position 1: [batch, 1, seq_len].
    """

    def __init__(self, device: str | None = None, cache_dir: str | None = None):
        from transformers import AutoModel, AutoTokenizer

        # LUAR-MUD's own remote code (model.py's mean_pooling) calls the
        # legacy `.type(other_tensor.type())` API, which raises
        # `ValueError: invalid type: 'torch.mps.FloatTensor'` on Apple
        # Silicon's MPS backend -- a bug in LUAR's code, not ours. CUDA and
        # CPU both work; MPS is deliberately excluded from auto-selection
        # until/unless LUAR's upstream code is fixed.
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(LUAR_MODEL_NAME, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(LUAR_MODEL_NAME, trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def _cache_key(self, text: str) -> str:
        h = hashlib.sha256()
        h.update(LUAR_CACHE_VERSION.encode("utf-8"))
        h.update(b"\0")
        h.update(LUAR_MODEL_NAME.encode("utf-8"))
        h.update(b"\0")
        h.update(str(LUAR_MAX_LENGTH).encode("utf-8"))
        h.update(b"\0")
        h.update(text.encode("utf-8"))
        return h.hexdigest()

    def _cache_path(self, key: str) -> Path:
        if self.cache_dir is None:
            raise RuntimeError("cache_dir is not configured")
        return self.cache_dir / key[:2] / f"{key}.npy"

    def _read_cache(self, key: str) -> np.ndarray | None:
        if self.cache_dir is None:
            return None
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            vec = np.load(path)
        except Exception:  # noqa: BLE001 -- corrupt cache entries are safely recomputed
            return None
        if vec.shape != (LUAR_DIM,):
            return None
        return vec.astype(np.float32, copy=False)

    def _write_cache(self, key: str, vec: np.ndarray) -> None:
        if self.cache_dir is None:
            return
        path = self._cache_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, vec.astype(np.float32, copy=False))
        tmp.replace(path)

    @torch.no_grad()
    def _encode_batch(self, batch: list[str]) -> np.ndarray:
        enc = self.tokenizer(batch, max_length=LUAR_MAX_LENGTH, truncation=True, padding=True, return_tensors="pt")
        input_ids = enc["input_ids"].unsqueeze(1).to(self.device)  # [batch, 1, seq_len]
        attention_mask = enc["attention_mask"].unsqueeze(1).to(self.device)
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        vecs = out.reshape(len(batch), LUAR_DIM).float().cpu().numpy()
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0  # guard zero norms (guide section 1a)
        return vecs / norms

    @torch.no_grad()
    def encode_episode(self, chunks: list[str], *, chunk_max_length: int = 128) -> np.ndarray:
        """Encodes one document as a multi-chunk episode -- LUAR's actual
        architecture per this class's docstring -- instead of encode()'s
        single-document-per-episode shortcut, which silently truncates at
        LUAR_MAX_LENGTH (512 tokens, ~380-400 English words). Chunking into
        short segments and feeding them as one multi-document episode avoids
        that truncation regardless of document length.

        Validated in docs/discrepancy_gutenberg_eval.md's "Follow-up
        (2026-08-16)" section: the single-doc approach loses to the shipped
        24-feature RMS score on long passages (0.676 vs 0.781 AUROC at 2000
        words); the episode approach beats it at every length tested
        (0.849-0.958 AUROC), and replicates on a real non-literary corpus
        (0.771-0.806 vs 0.657-0.670).

        Returns a single (512,) L2-normalized vector; no disk caching, since
        episodes are assembled per-request from arbitrary chunk boundaries
        rather than being a stable function of one input text alone.
        """
        enc = self.tokenizer(chunks, max_length=chunk_max_length, truncation=True, padding="max_length", return_tensors="pt")
        input_ids = enc["input_ids"].unsqueeze(0).to(self.device)  # [1, n_chunks, seq_len]
        attention_mask = enc["attention_mask"].unsqueeze(0).to(self.device)
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        vec = out.reshape(LUAR_DIM).float().cpu().numpy()
        norm = np.linalg.norm(vec)
        return (vec / norm if norm > 0 else vec).astype(np.float32, copy=False)

    @torch.no_grad()
    def encode(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        """Returns an (N, 512) L2-normalized float32 array, one row per
        input text, in the same order. Batch size doesn't affect output
        (each doc is encoded independently) -- only speed."""
        all_vecs = np.empty((len(texts), LUAR_DIM), dtype=np.float32)
        missing_positions: list[int] = []
        missing_texts: list[str] = []
        missing_keys: list[str] = []

        for i, text in enumerate(texts):
            key = self._cache_key(text) if self.cache_dir else ""
            cached = self._read_cache(key) if key else None
            if cached is not None:
                all_vecs[i] = cached
                continue
            missing_positions.append(i)
            missing_texts.append(text)
            missing_keys.append(key)

        for start in range(0, len(missing_texts), batch_size):
            batch = missing_texts[start : start + batch_size]
            vecs = self._encode_batch(batch)
            for offset, vec in enumerate(vecs):
                pos = missing_positions[start + offset]
                key = missing_keys[start + offset]
                all_vecs[pos] = vec
                if key:
                    self._write_cache(key, vec)
        return all_vecs


@dataclass
class ComboFeatures:
    tfidf: FeatureUnion
    luar: LuarEncoder

    def fit_transform(self, texts: list[str]) -> sp.csr_matrix:
        tfidf_matrix = self.tfidf.fit_transform(texts)
        luar_matrix = self.luar.encode(texts) * LUAR_UPWEIGHT
        return sp.hstack([tfidf_matrix, sp.csr_matrix(luar_matrix)], format="csr")

    def transform(self, texts: list[str]) -> sp.csr_matrix:
        tfidf_matrix = self.tfidf.transform(texts)
        luar_matrix = self.luar.encode(texts) * LUAR_UPWEIGHT
        return sp.hstack([tfidf_matrix, sp.csr_matrix(luar_matrix)], format="csr")


def build_combo_features(device: str | None = None, luar_cache_dir: str | None = None) -> ComboFeatures:
    return ComboFeatures(tfidf=build_tfidf_union(), luar=LuarEncoder(device=device, cache_dir=luar_cache_dir))
