PY ?= python

.PHONY: setup test package check score big train clean

setup:
	$(PY) -m pip install -r requirements-dev.txt

test:
	$(PY) -m pytest -q tests

package:
	$(PY) tools/build_submission.py

check: package
	$(PY) tools/check_submission.py dist/submission.zip

# local score on held-out albums, using the unpacked submission (dist/stage)
score: package
	$(PY) tools/local_score.py dist/stage data/holdout

big:
	$(PY) tools/make_big_album.py --rows 10000 --out data/big_album.txt

train:
	$(PY) training/train_segmenter.py
	$(PY) training/train_noise.py
	$(PY) training/train_story_type.py
	$(PY) training/train_key_photos.py

clean:
	rm -rf dist
