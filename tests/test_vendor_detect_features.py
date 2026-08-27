"""Network-free tests for vendor_detect feature helpers."""

import numpy as np
from pathlib import Path

from src.vendor_detect.features import LUAR_DIM, LuarEncoder


class FakeLuarEncoder(LuarEncoder):
    def __init__(self, cache_dir: str):
        self.cache_dir = Path(cache_dir)
        self.calls = 0

    def _encode_batch(self, batch: list[str]) -> np.ndarray:
        self.calls += 1
        rows = []
        for text in batch:
            value = (sum(text.encode("utf-8")) % 97) + 1
            vec = np.zeros((LUAR_DIM,), dtype=np.float32)
            vec[0] = value
            vec[1] = len(text)
            norm = np.linalg.norm(vec)
            rows.append(vec / norm)
        return np.vstack(rows)


def test_luar_encoder_cache_reuses_embeddings(tmp_path) -> None:
    first = FakeLuarEncoder(str(tmp_path))
    a = first.encode(["alpha", "beta"], batch_size=2)
    assert first.calls == 1

    second = FakeLuarEncoder(str(tmp_path))
    b = second.encode(["alpha", "beta"], batch_size=2)
    assert second.calls == 0
    np.testing.assert_allclose(a, b)


def test_luar_encoder_cache_preserves_requested_order(tmp_path) -> None:
    encoder = FakeLuarEncoder(str(tmp_path))
    original = encoder.encode(["alpha", "beta", "gamma"], batch_size=2)

    reordered = FakeLuarEncoder(str(tmp_path)).encode(["gamma", "alpha"], batch_size=2)

    np.testing.assert_allclose(reordered[0], original[2])
    np.testing.assert_allclose(reordered[1], original[0])
