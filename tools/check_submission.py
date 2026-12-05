"""Check a submission zip the way the server would, in an isolated process.

python tools/check_submission.py dist/submission.zip [--album data/holdout/x.txt] [--rows 10000]

Checks: size, solution_pipeline.py at the root, imports (only allowed libraries, no scipy),
import/run in a clean directory, output format (one row per event_id, no NaN, Noise <-> "-",
key_photo in {Y,-}), behaviour with missing values and time on a big album
(limit max(10 s, 60 s * rows / 10000)).
"""
import argparse
import ast
import pickle
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_big_album import COLUMNS, LABELS, enlarge, make_synthetic  # noqa: E402

ALLOWED = {"numpy", "pandas", "sklearn", "torch", "onnxruntime", "joblib", "threadpoolctl"}
RUNNER = r"""
import os, pickle, sys, time
root, inp, outp = sys.argv[1:4]
sys.path.insert(0, root)
os.chdir(os.path.dirname(inp))
t0 = time.perf_counter()
from solution_pipeline import SolutionPipeline
pipe = SolutionPipeline()
load = time.perf_counter() - t0
res = []
for name, df in pickle.load(open(inp, "rb")):
    t = time.perf_counter()
    out = pipe.process_album(df.copy())
    res.append((name, out, time.perf_counter() - t))
pickle.dump((load, res), open(outp, "wb"))
"""
fails = []


def fail(msg):
    fails.append(msg)
    print("FAIL:", msg)


def scan_imports(root: Path) -> None:
    local = {p.name for p in root.iterdir()} | {p.stem for p in root.glob("*.py")}
    for f in root.rglob("*.py"):
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except SyntaxError as e:
            fail(f"syntax error in {f.name}: {e}")
            continue
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [n.name.split(".")[0] for n in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            for n in names:
                if n not in sys.stdlib_module_names and n not in ALLOWED and n not in local:
                    fail(f"{f.relative_to(root)} imports '{n}', not available on the server")


def validate(name, album_in, out) -> None:
    if len(out) != len(album_in):
        return fail(f"[{name}] {len(out)} rows returned for {len(album_in)} input rows")
    for c in ("event_id", "story_id", "story_type", "key_photo"):
        if c not in out.columns:
            return fail(f"[{name}] missing column {c}")
    if out[["story_id", "story_type", "key_photo"]].isna().any().any():
        fail(f"[{name}] NaN in output columns")
    if out["event_id"].astype(str).duplicated().any() or set(out["event_id"].astype(str)) != set(album_in["event_id"].astype(str)):
        fail(f"[{name}] event_id must appear exactly once each")
    if not set(out["key_photo"].astype(str)) <= {"Y", "-"}:
        fail(f"[{name}] key_photo has values outside Y/-")
    noise = out["story_id"].astype(str) == "Noise"
    if (out.loc[noise, "story_type"].astype(str) != "-").any():
        fail(f"[{name}] Noise rows must have story_type '-'")
    if (out.loc[~noise, "story_type"].astype(str) == "-").any():
        fail(f"[{name}] non-Noise rows with story_type '-'")
    print(f"  [{name}] stories={out.loc[~noise, 'story_id'].nunique()} noise={noise.mean():.1%} "
          f"types={out.loc[~noise, 'story_type'].nunique()} keys={(out['key_photo'] == 'Y').mean():.1%}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("--album")
    ap.add_argument("--rows", type=int, default=10_000)
    a = ap.parse_args()

    zp = Path(a.zip)
    if zp.stat().st_size > 50 * 1024 * 1024:
        fail("zip larger than 50 MB")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        root = tmp / "unzipped"
        with zipfile.ZipFile(zp) as z:
            if "solution_pipeline.py" not in z.namelist():
                fail("solution_pipeline.py is not at the zip root")
                return 1
            z.extractall(root)
        scan_imports(root)

        small = make_synthetic(200, seed=1)
        missing = make_synthetic(200, seed=2)
        for c in ("Caption", "POI", "POI_cat", "AOI", "AOI_cat", "city", "district", "lat", "lng"):
            missing.loc[missing.sample(frac=0.4, random_state=3).index, c] = np.nan
        base = pd.read_csv(a.album, sep="\t") if a.album else make_synthetic(500, seed=4)
        big = enlarge(base, a.rows) if len(base) < a.rows else base
        cases = [("small", small), ("missing_values", missing), (f"big_{len(big)}", big)]
        cases = [(n, d[COLUMNS].copy()) for n, d in cases]

        inp, outp = tmp / "in.pkl", tmp / "out.pkl"
        pickle.dump(cases, open(inp, "wb"))
        r = subprocess.run([sys.executable, "-c", RUNNER, str(root), str(inp), str(outp)],
                           capture_output=True, text=True)
        if r.returncode:
            print(r.stderr[-3000:])
            fail("pipeline crashed (see traceback above)")
            return 1
        load, res = pickle.load(open(outp, "rb"))
        print(f"load time {load:.1f}s (limit 60 s)")
        if load > 60:
            fail("loading exceeds 60 s")
        for (name, out, el), (_, df) in zip(res, cases):
            limit = max(10.0, 60 * len(df) / 10_000)
            print(f"  [{name}] {len(df)} rows in {el:.2f}s (limit {limit:.0f}s)")
            if el > limit:
                fail(f"[{name}] too slow: {el:.1f}s > {limit:.0f}s")
            validate(name, df, out)
    print("\nOK" if not fails else f"\n{len(fails)} problem(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
