from __future__ import annotations

import numpy as np
import pandas as pd


def classify_noise(album: pd.DataFrame, segment_ids: np.ndarray) -> np.ndarray:
    if len(album) == 0:
        return np.empty(0, dtype=bool)
    text = pd.Series(album.get("Caption", "").fillna("").astype(str) if "Caption" in album else [""] * len(album))
    labels = pd.Series(album.get("Labels", "").fillna("").astype(str) if "Labels" in album else [""] * len(album))
    low = (text + " " + labels).str.lower()
    noise_terms = ("screenshot", "receipt", "blank", "blur", "duplicate", "document")
    noise = np.array([any(term in value for term in noise_terms) for value in low])
    gap = pd.to_numeric(album.get("Gap_from_prev", 0), errors="coerce").fillna(0).to_numpy(dtype=float)
    return noise | (gap < 0)
