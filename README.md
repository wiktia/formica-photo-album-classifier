# Smart Photo Album

Python baseline implementation for a Huawei Tech Arena photo-album story pipeline.

## Layout

- `src/album/`: feature extraction and model components
- `training/`: grouped CV training scripts
- `tools/`: scoring, packaging, validation, and data helpers
- `submission/`: competition-ready wrapper and model data
- `tests/`: output, missing-value, and latency checks
- `notebooks/`: EDA

## Setup

```bash
python -m pip install -r requirements.txt
export PYTHONPATH=src
pytest -q
```

Run local tooling:

```bash
make test
make score
make package
```

## Submission contract

`submission/solution_pipeline.py` defines `SolutionPipeline` with no-argument construction and `process_album(album) -> pandas.DataFrame`. It preserves every input `event_id` and appends `story_id`, `story_type`, and `key_photo`.
