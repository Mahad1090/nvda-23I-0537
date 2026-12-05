PY ?= python
DATASET_PATH ?= data/nvda.csv

.PHONY: test train

test:
	$(PY) -m pytest -q

train:
	DATASET_PATH=$(DATASET_PATH) $(PY) -m src.train  # replay mode trains on the visible replay history

# Self-contained replay rehearsal against the local mock (malformed bar + volatility shift -> alerts -> Slack).
# Separate compose project with its own volumes, deleted afterwards: demo models never reach the real stack.
DEMO = DATA_MODE=replay MARKET_API_URL=http://mock:9000 MARKET_API_TOKEN=demo-token SESSION_ID=demo-01 \
	POLL_SECONDS=2 docker compose -p nvda-demo --profile demo

.PHONY: demo demo-down
demo:
	$(DEMO) up --build -d

demo-down:
	$(DEMO) down -v
