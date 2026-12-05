def test_columns_and_rows(pipeline, album):
    out = pipeline.process_album(album.copy())
    assert len(out) == len(album)
    for c in ("event_id", "story_id", "story_type", "key_photo"):
        assert c in out.columns
    assert out["event_id"].astype(str).is_unique
    assert set(out["event_id"].astype(str)) == set(album["event_id"].astype(str))


def test_values(pipeline, album):
    out = pipeline.process_album(album.copy())
    assert not out[["story_id", "story_type", "key_photo"]].isna().any().any()
    assert set(out["key_photo"].astype(str)) <= {"Y", "-"}
    noise = out["story_id"].astype(str) == "Noise"
    assert (out.loc[noise, "story_type"].astype(str) == "-").all()
    assert (out.loc[~noise, "story_type"].astype(str) != "-").all()


def test_input_not_mutated(pipeline, album):
    before = album.copy()
    pipeline.process_album(album)
    assert list(album.columns) == list(before.columns)
