# Live Azure deployment test against a public instructor-style URL (2026-12-05)

- **Setup:** the local mock instructor API (`src/mock_server.py`, session `az-live-test`, 3 events, token-protected) was exposed publicly through an SSH tunnel (`localhost.run`, `https://<random>.lhr.life`).
- **Connect:** `POST https://nvda-23i-0537.wittywave-48e89af7.centralindia.azurecontainerapps.io/connect` with only `{url, token}`, exactly what the popup sends. The app discovered the session from `/v1/session` and switched to replay mode without a restart.
- **Result** (`mock_state.json`, recorded by the mock):
  - Azure fetched the warm-up, then 3 OPEN events, and submitted 3 accepted predictions (evt-0001..0003, all PREDICTED UP, p = 0.55, 0.5333, 0.55, model nvda-v2).
  - It delivered 15 central evidence envelopes and ended in state FINISHED with a receipt.
- **Why nvda-v2:** nvda-v3 is trained through 2018-02-07, after these as_of dates, so it is never used for them (no future data). The newest earlier promoted model serves instead.
- The tunnel and mock were shut down after the test; the token was a throw-away test value.
