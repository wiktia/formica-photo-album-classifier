from __future__ import annotations

import numpy as np
import pandas as pd


def select_key_photos(album: pd.DataFrame, segment_ids: np.ndarray, noise_mask: np.ndarray) -> np.ndarray:
    n = len(album)
    result = np.full(n, "-", dtype="U1")
    if n == 0:
        return result
    gap = pd.to_numeric(album.get("Gap_from_prev", 0), errors="coerce")
    text = album.get("Caption", "").fillna("").astype(str) if "Caption" in album else pd.Series([""] * n)
    score = np.nan_to_num(gap.fillna(0).to_numpy(dtype=float), nan=0.0) * 0.0
    for i, value in enumerate(text.str.len() if hasattr(text, "str") else pd.Series(text).str.len()):
        score[i] += float(value)
    for sid in np.unique(segment_ids):
        indexes = np.flatnonzero((segment_ids == sid) & ~noise_mask)
        if len(indexes):
            winner = indexes[int(np.argmax(score[indexes]))]
            result[winner] = "Y"
    return result
