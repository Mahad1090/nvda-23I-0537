PY ?= python
DATASET_PATH ?= data/nvda.csv

.PHONY: test train

test:
	$(PY) -m pytest -q

train:
	DATASET_PATH=$(DATASET_PATH) $(PY) -m src.train  # replay mode trains on the visible replay history
