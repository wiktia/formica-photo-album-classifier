"""Build dist/submission.zip (solution_pipeline.py at the zip root, max 50 MB).

python tools/build_submission.py [--layout auto|flat|src]

Copies submission/solution_pipeline.py, submission/pipeline_data/ and the package src/album/.
The package location inside the zip depends on how solution_pipeline.py imports it:
  flat -> album/            (for `from album...`)
  src  -> src/album/        (for `from src.album...` or a sys.path hack pointing at src/)
auto picks `src` if the wrapper mentions "src", otherwise `flat`.
dist/stage/ is the unpacked result; tools/local_score.py can be pointed at it.
"""
import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIMIT = 50 * 1024 * 1024
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".gitkeep", ".ipynb_checkpoints")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", choices=["auto", "flat", "src"], default="auto")
    ap.add_argument("--out", default=str(ROOT / "dist" / "submission.zip"))
    a = ap.parse_args()

    wrapper = ROOT / "submission" / "solution_pipeline.py"
    if not wrapper.exists():
        print("ERROR: submission/solution_pipeline.py not found")
        return 1
    layout = a.layout
    if layout == "auto":
        layout = "src" if "src" in wrapper.read_text(encoding="utf-8") else "flat"

    stage = ROOT / "dist" / "stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    shutil.copy2(wrapper, stage / "solution_pipeline.py")
    data = ROOT / "submission" / "pipeline_data"
    if data.exists():
        shutil.copytree(data, stage / "pipeline_data", ignore=IGNORE)
    pkg = ROOT / "src" / "album"
    if layout == "flat":
        shutil.copytree(pkg, stage / "album", ignore=IGNORE)
    else:
        shutil.copytree(pkg, stage / "src" / "album", ignore=IGNORE)
        (stage / "src" / "__init__.py").touch()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(stage.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(stage).as_posix())
    size = out.stat().st_size
    print(f"layout={layout}")
    with zipfile.ZipFile(out) as z:
        for i in z.infolist():
            print(f"  {i.file_size / 1024:9.1f} KB  {i.filename}")
    print(f"{out}  {size / 1024 / 1024:.2f} MB (limit 50 MB)")
    if size > LIMIT:
        print("ERROR: zip exceeds 50 MB")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
