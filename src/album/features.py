from __future__ import annotations

import numpy as np
import pandas as pd


def numeric_features(album: pd.DataFrame) -> np.ndarray:
    if album.empty:
        return np.empty((0, 4), dtype=float)
    gap = pd.to_numeric(album.get("Gap_from_prev"), errors="coerce")
    lat = pd.to_numeric(album.get("lat"), errors="coerce")
    lng = pd.to_numeric(album.get("lng"), errors="coerce")
    ts = pd.to_datetime(album.get("timestamp"), errors="coerce", utc=True)
    hour = ts.dt.hour.fillna(-1).astype(float)
    return np.column_stack([
        np.nan_to_num(gap.fillna(0).to_numpy(dtype=float), nan=0.0),
        np.nan_to_num(lat.fillna(0).to_numpy(dtype=float), nan=0.0),
        np.nan_to_num(lng.fillna(0).to_numpy(dtype=float), nan=0.0),
        hour.to_numpy(dtype=float),
    ])


def text_features(album: pd.DataFrame) -> np.ndarray:
    cols = ["Caption", "Labels", "POI", "POI_cat", "AOI", "AOI_cat", "city", "district"]
    available = [c for c in cols if c in album.columns]
    if not available:
        return np.array([""] * len(album), dtype=object)
    frame = album[available].fillna("").astype(str)
    return frame.agg(" ".join, axis=1).to_numpy()
