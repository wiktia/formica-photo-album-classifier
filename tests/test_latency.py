import time

from make_big_album import COLUMNS, make_synthetic


def test_10k_photos_within_limit(pipeline):
    big = make_synthetic(10_000, seed=5)[COLUMNS]
    t = time.perf_counter()
    out = pipeline.process_album(big)
    elapsed = time.perf_counter() - t
    assert len(out) == len(big)
    # server limit is 60 s per 10k photos; keep a 2x safety margin for a slower machine
    assert elapsed < 30, f"{elapsed:.1f}s"
