"""Photo-level noise detector (story_id == "Noise") on time/space/missingness features.

python training/train_noise.py [--data data/train] [--out submission/pipeline_data/noise.joblib]

Out-of-fold (album-level CV) probabilities are used to pick the threshold maximising F1.
Saves {"model", "features", "threshold", "sklearn"}. Features: training/cv.py PHOTO_FEATURES.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

from cv import PHOTO_FEATURES, ROOT, album_folds, load_albums, photo_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "train"))
    ap.add_argument("--out", default=str(ROOT / "submission" / "pipeline_data" / "noise.joblib"))
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()

    albums = load_albums(a.data)
    X = [photo_features(df)[PHOTO_FEATURES] for df in albums]
    y = [(df["story_id"].astype(str) == "Noise").to_numpy() for df in albums]
    print(f"noise share: {np.concatenate(y).mean():.1%}")

    def new():
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced")

    oof_p, oof_y = [], []
    for tr, va in album_folds(len(albums), a.folds):
        m = new().fit(pd.concat([X[i] for i in tr]), np.concatenate([y[i] for i in tr]))
        for i in va:
            oof_p.append(m.predict_proba(X[i])[:, 1])
            oof_y.append(y[i])
    p, t = np.concatenate(oof_p), np.concatenate(oof_y)
    grid = np.arange(0.1, 0.95, 0.05)
    f1s = [f1_score(t, p >= g) for g in grid]
    thr = float(grid[int(np.argmax(f1s))])
    print(f"OOF noise F1 {max(f1s):.3f} at threshold {thr:.2f} | accuracy {((p >= thr) == t).mean():.3f}")

    model = new().fit(pd.concat(X), np.concatenate(y))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": PHOTO_FEATURES, "threshold": thr, "sklearn": sklearn.__version__}, a.out, compress=3)
    print("saved", a.out)


if __name__ == "__main__":
    main()
