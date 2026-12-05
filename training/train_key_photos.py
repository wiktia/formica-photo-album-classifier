"""Key photo ("Highlight Moments") scorer.

python training/train_key_photos.py [--data data/train] [--out submission/pipeline_data/key_photos.joblib]

Per photo inside a story: position in story, distance from the middle, story size, caption length,
caption centrality (cosine to story TF-IDF centroid), gaps and missingness. Gradient boosting gives
P(key). Selection rule: photos with P >= threshold, at least 1 per story (cap 15). Threshold is tuned on
out-of-fold predictions to maximise the mean album F1 (the metric). Saves
{"model", "vectorizer", "threshold", "features", "sklearn"}; use key_features() at inference time too.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from cv import ROOT, album_folds, load_albums, photo_features, time_order

FEATURES = ["rel_pos", "center_dist", "n_story", "cap_len", "centrality", "gap_prev_min",
            "gap_next_min", "poi_missing", "aoi_missing"]
MAX_KEYS = 15


def key_features(df: pd.DataFrame, story_ids: np.ndarray, vec) -> pd.DataFrame:
    """Features for every photo of df given story ids ("Noise" rows get NaN). Row order of df kept."""
    base = photo_features(df)
    n = len(df)
    out = pd.DataFrame(np.nan, index=df.index, columns=FEATURES)
    for c in ("cap_len", "gap_prev_min", "gap_next_min", "poi_missing", "aoi_missing"):
        out[c] = base[c]
    X = normalize(vec.transform(df["Caption"].fillna("").astype(str)))
    order = time_order(df)
    rank = np.empty(n)
    rank[order] = np.arange(n)
    sids = np.asarray(story_ids).astype(str)
    for sid in np.unique(sids[sids != "Noise"]):
        idx = np.flatnonzero(sids == sid)
        idx = idx[np.argsort(rank[idx])]
        k = len(idx)
        rel = np.linspace(0, 1, k) if k > 1 else np.array([0.5])
        cen = np.asarray(X[idx].mean(axis=0)).ravel()
        norm = np.linalg.norm(cen)
        cent = (X[idx] @ cen) / norm if norm else np.zeros(k)
        out.iloc[idx, out.columns.get_loc("rel_pos")] = rel
        out.iloc[idx, out.columns.get_loc("center_dist")] = np.abs(rel - 0.5)
        out.iloc[idx, out.columns.get_loc("n_story")] = k
        out.iloc[idx, out.columns.get_loc("centrality")] = np.asarray(cent).ravel()
    return out[FEATURES]


def select(prob: np.ndarray, story_ids: np.ndarray, thr: float) -> np.ndarray:
    """Boolean key mask: P>=thr, at least 1 and at most MAX_KEYS per story; Noise never key."""
    sids = np.asarray(story_ids).astype(str)
    key = np.zeros(len(prob), bool)
    for sid in np.unique(sids[sids != "Noise"]):
        idx = np.flatnonzero(sids == sid)
        top = idx[np.argsort(-prob[idx])]
        chosen = top[prob[top] >= thr][:MAX_KEYS]
        key[chosen if len(chosen) else top[:1]] = True
    return key


def album_f1(true, pred):
    s = true.sum() + pred.sum()
    return 1.0 if s == 0 else 2 * (true & pred).sum() / s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "train"))
    ap.add_argument("--out", default=str(ROOT / "submission" / "pipeline_data" / "key_photos.joblib"))
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()

    albums = load_albums(a.data)
    vec = TfidfVectorizer(max_features=20_000, sublinear_tf=True).fit(
        pd.concat([d["Caption"] for d in albums]).fillna("").astype(str))
    F = [key_features(d, d["story_id"].to_numpy(str), vec) for d in albums]
    Y = [(d["key_photo"].astype(str) == "Y").to_numpy() for d in albums]
    S = [d["story_id"].to_numpy(str) for d in albums]
    print(f"key share inside stories: {np.concatenate([y[s != 'Noise'] for y, s in zip(Y, S)]).mean():.1%}")

    def new():
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, class_weight="balanced")

    def fit(idx):
        Xtr = pd.concat([F[i][S[i] != "Noise"] for i in idx])
        ytr = np.concatenate([Y[i][S[i] != "Noise"] for i in idx])
        return new().fit(Xtr, ytr)

    oof = {}
    for tr, va in album_folds(len(albums), a.folds):
        m = fit(tr)
        for i in va:
            oof[i] = m.predict_proba(F[i].fillna(np.nan))[:, 1]
    grid = np.arange(0.2, 0.96, 0.05)
    scores = [np.mean([album_f1(Y[i], select(oof[i], S[i], g)) for i in oof]) for g in grid]
    thr = float(grid[int(np.argmax(scores))])
    print(f"OOF mean album F1 {max(scores):.3f} at threshold {thr:.2f}")

    model = fit(range(len(albums)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "vectorizer": vec, "threshold": thr, "features": FEATURES,
                 "sklearn": sklearn.__version__}, a.out, compress=3)
    print("saved", a.out)


if __name__ == "__main__":
    main()
