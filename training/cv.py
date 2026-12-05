"""Shared helpers for the training scripts: loading, album-level CV, features.

Splits are ALWAYS made by album (never by photo) to avoid leakage between stories.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

PHOTO_FEATURES = ["gap_prev_min", "gap_next_min", "dist_prev_km", "dist_next_km",
                  "poi_missing", "aoi_missing", "cap_len", "hour", "dow"]


def load_albums(directory) -> list[pd.DataFrame]:
    albums = []
    for p in sorted(Path(directory).glob("*.txt")):
        df = pd.read_csv(p, sep="\t")
        df["album"] = p.stem
        albums.append(df)
    if not albums:
        raise SystemExit(f"No .txt albums in {directory}. Put the training albums there (see data/README.md).")
    return albums


def album_folds(n_albums: int, n_splits: int = 5, seed: int = 0):
    """Yield (train_idx, val_idx) over ALBUM indices."""
    n_splits = max(2, min(n_splits, n_albums))
    if n_albums < 2:
        raise SystemExit("Need at least 2 albums for album-level CV.")
    yield from KFold(n_splits, shuffle=True, random_state=seed).split(np.arange(n_albums))


def time_order(df: pd.DataFrame) -> np.ndarray:
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    return np.argsort(ts.to_numpy(), kind="stable")


def haversine_km(lat1, lng1, lat2, lng2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lng2 - lng1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def photo_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-photo time/space/missingness features, returned in the row order of df. NaN = unknown."""
    n = len(df)
    order = time_order(df)
    ts = pd.to_datetime(df["timestamp"], errors="coerce").iloc[order]
    lat = pd.to_numeric(df["lat"], errors="coerce").to_numpy(float)[order]
    lng = pd.to_numeric(df["lng"], errors="coerce").to_numpy(float)[order]
    gap_prev = ts.diff().dt.total_seconds().div(60).to_numpy()
    gap_next = (ts.shift(-1) - ts).dt.total_seconds().div(60).to_numpy()
    dist_prev = np.full(n, np.nan)
    if n > 1:
        dist_prev[1:] = haversine_km(lat[:-1], lng[:-1], lat[1:], lng[1:])
    dist_next = np.append(dist_prev[1:], np.nan) if n else dist_prev
    cols = {
        "gap_prev_min": gap_prev, "gap_next_min": gap_next,
        "dist_prev_km": dist_prev, "dist_next_km": dist_next,
        "poi_missing": df["POI"].isna().to_numpy(float)[order],
        "aoi_missing": df["AOI"].isna().to_numpy(float)[order],
        "cap_len": df["Caption"].fillna("").astype(str).str.len().to_numpy(float)[order],
        "hour": ts.dt.hour.to_numpy(float), "dow": ts.dt.dayofweek.to_numpy(float),
    }
    out = {}
    for k, v in cols.items():
        arr = np.empty(n)
        arr[order] = v
        out[k] = arr
    return pd.DataFrame(out, index=df.index)


def _slug(x) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(x).lower()).strip("_")


def story_text(sub: pd.DataFrame) -> str:
    """One document per story: captions + POI/AOI category tokens."""
    parts = sub["Caption"].fillna("").astype(str).tolist()
    for col, pre in (("POI_cat", "poicat_"), ("AOI_cat", "aoicat_")):
        parts += [pre + _slug(v) for v in sub[col].dropna()]
    return " ".join(parts)


def story_documents(albums: list[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for ai, df in enumerate(albums):
        df = df[df["story_id"].astype(str) != "Noise"]
        for sid, sub in df.groupby(df["story_id"].astype(str)):
            rows.append({"album_idx": ai, "story_id": sid, "n": len(sub), "text": story_text(sub),
                         "story_type": sub["story_type"].astype(str).mode().iat[0]})
    return pd.DataFrame(rows)
