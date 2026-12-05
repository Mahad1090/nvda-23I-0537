# Individual challenge: 23I-0537

**Status:** waiting for the instructor's individualized exercise. It will be recorded here with the change made, the commands run and the evidence produced.

## Live deployment requested in the lab
- Instructor request: an Azure-hosted live URL whose page asks (popup) for the instructor API URL, after which the app predicts the announced session(s) from that server's data.
- Implementation: `GET /` serves `src/static/index.html` (popup); `POST /connect` validates the URL, discovers the session from `/v1/session` when none is given, and restarts the agent in replay mode without a container restart (`tests/test_api.py::test_home_page_and_connect_with_only_a_url`).
- Deployment: Azure Container Apps, image `ghcr.io/mahad1090/nvda-23i-0537:sha-c722afc`. URL: https://nvda-23i-0537.wittywave-48e89af7.centralindia.azurecontainerapps.io.
