"""Story type classifier: TF-IDF over story-level text + logistic regression.

python training/train_story_type.py [--data data/train] [--out submission/pipeline_data/story_type.joblib]

Prints album-level CV accuracy (story-level and photo-weighted, the latter matches the metric),
then fits on all albums and saves {"model", "classes", "sklearn"}.
The model predicts from story_text(sub) (see training/cv.py): wire the same text builder into src/album/story_type.py.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from cv import ROOT, album_folds, load_albums, story_documents


def make_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=50_000)),
        ("lr", LogisticRegression(C=10, max_iter=2000)),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "train"))
    ap.add_argument("--out", default=str(ROOT / "submission" / "pipeline_data" / "story_type.joblib"))
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()

    albums = load_albums(a.data)
    docs = story_documents(albums)
    print(f"{len(albums)} albums, {len(docs)} stories, {docs.story_type.nunique()} types")
    print(docs.story_type.value_counts().to_string())

    acc, wacc = [], []
    for tr, va in album_folds(len(albums), a.folds):
        d_tr, d_va = docs[docs.album_idx.isin(tr)], docs[docs.album_idx.isin(va)]
        if d_va.empty or d_tr.story_type.nunique() < 2:
            continue
        m = make_model().fit(d_tr.text, d_tr.story_type)
        ok = (m.predict(d_va.text) == d_va.story_type.to_numpy())
        acc.append(ok.mean())
        wacc.append(np.average(ok, weights=d_va.n))
    print(f"CV story accuracy {np.mean(acc):.3f} | photo-weighted {np.mean(wacc):.3f}")

    model = make_model().fit(docs.text, docs.story_type)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": list(model.classes_), "sklearn": sklearn.__version__}, a.out, compress=3)
    print("saved", a.out)


if __name__ == "__main__":
    main()
