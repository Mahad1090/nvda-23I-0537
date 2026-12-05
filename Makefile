PY ?= python
DATASET_PATH ?= data/nvda.csv

.PHONY: test train

test:
	$(PY) -m pytest -q

train:
	$(PY) -m src.train --data $(DATASET_PATH)
