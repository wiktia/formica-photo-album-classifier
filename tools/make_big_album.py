"""Synthetic / enlarged albums for latency and format tests.

python tools/make_big_album.py --rows 10000 --out data/big_album.txt
python tools/make_big_album.py --source data/train/album_01.txt --rows 10000 --out data/big_album.txt

Without --source a synthetic album is generated (random stories, noise, missing values).
With --source the album is tiled in time (each copy shifted by 30 days, ids made unique).
Output is in the training format (labels included) and can be fed to tools/local_score.py.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["event_id", "timestamp", "Gap_from_prev", "Labels", "POI", "POI_cat", "AOI",
           "AOI_cat", "city", "district", "lat", "lng", "Caption"]
LABELS = ["story_id", "story_type", "key_photo"]

_TYPES = {
    "concert": (["stage", "crowd", "band playing on stage", "guitar", "stage lights", "singer"], "stadium"),
    "birthday": (["cake with candles", "friends at a table", "balloons", "gift boxes", "party"], "restaurant"),
    "travel": (["old town street", "mountain view", "airport", "hotel room", "landmark"], "tourist attraction"),
    "amusement_park": (["roller coaster", "ferris wheel", "queue at ride", "cotton candy"], "amusement park"),
    "exhibition": (["painting on wall", "sculpture", "gallery hall", "museum visitors"], "museum"),
}
_CITIES = [("Katowice", 50.26, 19.02), ("Krakow", 50.06, 19.94), ("Warsaw", 52.23, 21.01), ("Gdansk", 54.35, 18.65)]


def make_synthetic(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, t, sid = [], pd.Timestamp("2025-03-01 08:00:00"), 0

    def row(ts, city, lat, lng, caption, poi_cat, story_id, story_type, key):
        miss = rng.random() < 0.2
        return {
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"), "Labels": "x",
            "POI": np.nan if miss else f"{city} place {rng.integers(5)}",
            "POI_cat": np.nan if miss else poi_cat,
            "AOI": np.nan if rng.random() < 0.3 else f"{city} area", "AOI_cat": np.nan if rng.random() < 0.3 else "park",
            "city": city, "district": np.nan if rng.random() < 0.1 else "Centrum",
            "lat": lat, "lng": lng,
            "Caption": np.nan if rng.random() < 0.05 else caption,
            "story_id": story_id, "story_type": story_type, "key_photo": key,
        }

    while len(rows) < n:
        city, la, lo = _CITIES[rng.integers(len(_CITIES))]
        if rng.random() < 0.2:
            t += pd.Timedelta(hours=float(rng.uniform(1, 10)))
            rows.append(row(t, city, la + rng.normal(0, .05), lo + rng.normal(0, .05), "a random object", "shop", "Noise", "-", "-"))
            continue
        stype = list(_TYPES)[rng.integers(len(_TYPES))]
        words, pcat = _TYPES[stype]
        sid += 1
        size = int(rng.integers(5, 40))
        keys = set(rng.choice(size, size=max(1, size // 7), replace=False).tolist())
        for i in range(size):
            t += pd.Timedelta(minutes=float(rng.uniform(0.5, 10)))
            if rng.random() < 0.05:
                rows.append(row(t, city, la, lo, "blurry photo", pcat, "Noise", "-", "-"))
            else:
                rows.append(row(t, city, la + rng.normal(0, .002), lo + rng.normal(0, .002),
                                f"{words[rng.integers(len(words))]} {words[rng.integers(len(words))]}",
                                pcat, f"story_{sid}", stype, "Y" if i in keys else "-"))
        t += pd.Timedelta(hours=float(rng.uniform(4, 48)))
    df = pd.DataFrame(rows[:n])
    df.insert(0, "event_id", [f"e{i}" for i in range(len(df))])
    gaps = pd.to_datetime(df["timestamp"]).diff().dt.total_seconds().div(60).fillna(0)
    df.insert(2, "Gap_from_prev", gaps.round(2))
    return df[COLUMNS + LABELS]


def enlarge(album: pd.DataFrame, rows: int) -> pd.DataFrame:
    reps = math.ceil(rows / len(album))
    ts = pd.to_datetime(album["timestamp"])
    parts = []
    for k in range(reps):
        part = album.copy()
        if k:
            part["event_id"] = part["event_id"].astype(str) + f"_{k}"
            part["timestamp"] = (ts + pd.Timedelta(days=30 * k)).dt.strftime("%Y-%m-%d %H:%M:%S")
            if "story_id" in part:
                part["story_id"] = part["story_id"].astype(str).where(part["story_id"].astype(str) == "Noise",
                                                                      part["story_id"].astype(str) + f"_{k}")
        parts.append(part)
    return pd.concat(parts, ignore_index=True).iloc[:rows].copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source")
    ap.add_argument("--rows", type=int, default=10_000)
    ap.add_argument("--out", default="data/big_album.txt")
    a = ap.parse_args()
    df = enlarge(pd.read_csv(a.source, sep="\t"), a.rows) if a.source else make_synthetic(a.rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, sep="\t", index=False)
    print(f"wrote {len(df)} rows to {a.out}")


if __name__ == "__main__":
    main()
