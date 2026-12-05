"""Score a solution locally on training albums.

python local_score.py SOLUTION_DIR ALBUM_DIR

SOLUTION_DIR holds solution_pipeline.py (and pipeline_data/). ALBUM_DIR holds album .txt
files in the training format, for example albums held out from your own training.

This script is provided for illustration: it computes the same scores as the evaluation
server, but it is not the code the server runs, and the server applies the resource limits
from the task description.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

INPUT_COLUMNS = [
    "event_id", "timestamp", "Gap_from_prev", "Labels", "POI", "POI_cat", "AOI",
    "AOI_cat", "city", "district", "lat", "lng", "Caption",
]


def segmentation(true_ids: np.ndarray, pred_ids: np.ndarray) -> float:
    """Match stories one to one by IoU; extra and missing stories both cost points."""
    true_sets = [set(np.flatnonzero(true_ids == s)) for s in np.unique(true_ids[true_ids != "Noise"])]
    pred_sets = [set(np.flatnonzero(pred_ids == s)) for s in np.unique(pred_ids[pred_ids != "Noise"])]
    if not true_sets or not pred_sets:
        return float(not true_sets and not pred_sets)
    iou = np.array([[len(t & p) / len(t | p) for p in pred_sets] for t in true_sets])
    rows, cols = linear_sum_assignment(-iou)
    return iou[rows, cols].sum() / max(len(true_sets), len(pred_sets))


def score_album(pred: pd.DataFrame, album: pd.DataFrame) -> dict[str, float]:
    ids = pred["event_id"].astype(str)
    event_ids = album.event_id.astype(str)
    assert len(ids) == len(event_ids) and set(ids) == set(event_ids), "each event_id exactly once"
    pred = pred[["story_id", "story_type", "key_photo"]]
    assert not pred.isna().any().any(), "no missing values"
    pred = pred.astype(str).set_axis(ids.to_numpy()).loc[event_ids]
    assert set(pred.key_photo) <= {"Y", "-"}, "key_photo is 'Y' or '-'"

    true_key, pred_key = album.key_photo.to_numpy(str) == "Y", pred.key_photo.to_numpy() == "Y"
    n_keys = true_key.sum() + pred_key.sum()
    scores = {
        "story_type": (pred.story_type.to_numpy() == album.story_type.to_numpy()).mean(),
        "segmentation": segmentation(album.story_id.to_numpy(str), pred.story_id.to_numpy()),
        "highlights": 1.0 if n_keys == 0 else 2 * (true_key & pred_key).sum() / n_keys,
    }
    scores["total"] = 0.3 * scores["story_type"] + 0.3 * scores["segmentation"] + 0.4 * scores["highlights"]
    return scores


def main() -> None:
    solution, albums = map(Path, sys.argv[1:3])
    sys.path.insert(0, str(solution.resolve()))
    from solution_pipeline import SolutionPipeline

    pipeline = SolutionPipeline()
    totals = []
    for path in sorted(albums.glob("*.txt")):
        album = pd.read_csv(path, sep="\t")
        start = time.perf_counter()
        pred = pipeline.process_album(album[INPUT_COLUMNS].copy())
        elapsed = time.perf_counter() - start
        scores = score_album(pred, album)
        # process_album may take 60 s per 10,000 photos (at least 10 s); loading is not counted.
        slow = " TOO SLOW: scores 0" if elapsed > max(10.0, 60 * len(album) / 10_000) else ""
        totals.append(0.0 if slow else 100 * scores["total"])
        parts = " ".join(f"{k}={100 * v:.2f}" for k, v in scores.items())
        print(f"{path.stem}: {parts} time={elapsed:.2f}s{slow}")
    print(f"Score: {sum(totals) / len(totals):.2f}/100 over {len(totals)} albums")


if __name__ == "__main__":
    main()
