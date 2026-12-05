"""Baseline segmentation: new story when time gap OR distance to previous photo exceeds a threshold.

python training/train_segmenter.py [--data data/train] [--out submission/pipeline_data/segmenter.json]

Grid-searches (max_gap_min, max_dist_km) maximising the mean segmentation score of tools/local_score.py
(needs scipy, dev only). Noise photos inside true stories are kept in the predicted segments here;
the noise detector is trained separately (train_noise.py).
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from cv import ROOT, load_albums, photo_features, time_order
from local_score import segmentation

GAPS = [5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 480]
DISTS = [0.2, 0.5, 1, 2, 5, 10, 25, 50, 1e9]


def segment(f, order, max_gap, max_dist):
    g, d = f.gap_prev_min.to_numpy()[order], f.dist_prev_km.to_numpy()[order]
    brk = (g > max_gap) | (d > max_dist)  # NaN compares False -> no break
    ids = np.empty(len(order), dtype=object)
    ids[order] = np.cumsum(brk).astype(str)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "train"))
    ap.add_argument("--out", default=str(ROOT / "submission" / "pipeline_data" / "segmenter.json"))
    a = ap.parse_args()
    albums = load_albums(a.data)
    prep = [(df["story_id"].to_numpy(str), photo_features(df), time_order(df)) for df in albums]
    best = (-1, None)
    for gap, dist in itertools.product(GAPS, DISTS):
        s = np.mean([segmentation(t, segment(f, o, gap, dist)) for t, f, o in prep])
        if s > best[0]:
            best = (s, (gap, dist))
    print(f"best segmentation {best[0]:.3f} at max_gap_min={best[1][0]}, max_dist_km={best[1][1]}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"max_gap_min": best[1][0], "max_dist_km": best[1][1], "cv_score": best[0]}, open(a.out, "w"))
    print("saved", a.out)


if __name__ == "__main__":
    main()
