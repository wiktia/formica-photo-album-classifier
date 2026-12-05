PYTHONPATH := src

.PHONY: test score package check big-album

test:
	PYTHONPATH=$(PYTHONPATH) pytest -q

score:
	PYTHONPATH=$(PYTHONPATH) python tools/local_score.py

package:
	python tools/build_submission.py

check:
	python tools/check_submission.py

big-album:
	python tools/make_big_album.py
