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

## Project structure

### `src/album/` - feature extraction and model components

Contains the main project logic:

- **Feature extraction** calculates image features such as time gaps, distances, and caption length.
- **Model components** split the album into stories, detect noise, recognize story types, and select key photos.
- **Modules:** `segmentation.py`, `noise.py`, `story_type.py`, and `key_photos.py`.

### `training/` - grouped cross-validation training scripts

Contains scripts for training individual models.

**Cross-validation (CV)** splits the data into multiple parts, trains on some parts, and validates on the remaining parts. **Grouped CV** splits complete albums rather than individual photos, preventing photos from the same story from appearing in both the training and test sets.

### `tools/` - scoring, packaging, validation, and data helpers

- **Scoring:** `local_score.py` calculates the local score using the same approach as the server.
- **Packaging:** `build_submission.py` creates the ZIP file for submission.
- **Validation:** `check_submission.py` validates the submission ZIP.
- **Data helpers:** `make_big_album.py` creates a large test album.

### `submission/` - competition-ready wrapper and model data

Contains everything included in the competition ZIP:

- `solution_pipeline.py` is a wrapper with the `SolutionPipeline` class required by the competition.
- `pipeline_data/` contains the trained models.

### `tests/` - output, missing-value, and latency checks

The automated tests verify:

- that the output has the correct format,
- that the program handles missing data, such as empty POI fields or missing captions,
- that execution stays within the time limit.

### `notebooks/` - exploratory data analysis

Jupyter notebooks for **EDA (exploratory data analysis)**: examining data distributions, noise levels, story lengths, and other patterns before building the model.