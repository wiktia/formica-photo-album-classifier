import numpy as np


def test_missing_values_do_not_crash(pipeline, album):
    a = album.copy()
    for c in ("Caption", "POI", "POI_cat", "AOI", "AOI_cat", "city", "district", "lat", "lng"):
        a.loc[a.sample(frac=0.5, random_state=0).index, c] = np.nan
    out = pipeline.process_album(a)
    assert len(out) == len(a)
    assert not out[["story_id", "story_type", "key_photo"]].isna().any().any()


def test_tiny_albums(pipeline, album):
    for n in (1, 2, 5):
        out = pipeline.process_album(album.head(n).copy())
        assert len(out) == n
