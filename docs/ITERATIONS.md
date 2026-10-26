# Iteration log

How the project was built and hardened, and which defects testing actually found. Each iteration ended with a test run; the fix for each finding is in the code.

## Iteration 1: ML pipeline

Built the synthetic data generator, validation, cross-validated model selection (scaler inside the pipeline), baseline, quality gate, checksummed export and round-trip check.

* **Found:** the first label thresholds gave a skewed split (about 33 / 53 / 14 %); the first attendance distribution never produced values below 50 although the API accepts 0 to 100. Both were re-tuned (now about 23 / 51 / 26 %, attendance down to about 16) and covered by tests.

## Iteration 2: Backend

FastAPI app, strict Pydantic schema, model service that verifies checksums, feature order and class order at startup, SQLAlchemy model, background-task logging, CORS, safe `500`s, tests.

* **Found by static analysis:** a forward-reference type in a FastAPI dependency; replaced.

## Iteration 3: Frontend

React components, validation, API client with timeout and cancellation, request hook, unit tests, then a real-browser test against a mock API that follows FastAPI's contract.

* **Found by the unit tests:** one test hung for 60 s. Root cause: `predict()` still sent a request when the caller's abort signal was already aborted. It now stops before sending anything.
* **Found by the browser test:** the page scrolled sideways on a 375 px phone (387 px wide) because a `1fr` grid track cannot shrink below its content. Fixed with `minmax(0, 1fr)`.

## Iteration 4: Inference speed and spec conformance

* Measured: about 10 ms per prediction; calling both `predict` and `predict_proba` doubles it. The label is derived from `predict_proba` (identical to `predict` on 20,000 random inputs); a test now guards that equivalence.

## Iteration 5: Notebook

Executed every cell and stored real outputs (Jupyter is not available in the build environment, so a small runner did it; the file is a standard nbformat 4.5 notebook). The notebook also re-runs cleanly as a plain script.

* **Found:** several sentences in my own commentary were not supported by the outputs (for example "nearly memorises its training data" when train accuracy was 94.4 % against 85.8 % on test). Rewritten to match the numbers.

## Iteration 6: Real PostgreSQL

Started PostgreSQL 16 and applied `schema.sql`: idempotent, `timestamptz` default, and all 11 invalid rows (out of range, `NaN`, `Infinity`) rejected by name. Turned this into `sql/verify_schema.sh`.

* **Found:** the first version of the script reported false failures because it read only the last line of psql's error text. Fixed, then proven with deliberately broken schemas (it fails and names exactly which rows slipped through).

## Iteration 7: Security and failure-mode review

Added a request-size limit, a per-client rate limit, a database connect timeout, lazy table creation with a write cooldown (circuit breaker), real-client-IP handling behind a proxy, security headers with a Content-Security-Policy, and a `uvicorn main:app` shim.

* **Found while writing the tests:** an error raised by the application after a correct `413` would have surfaced as a server error; the middleware now ignores it.
* **Proven by mutation testing:** six deliberate bugs in the middleware (wrong middleware order, off-by-one, window never sliding, size checks removed, preflight counted) were each caught by the tests.
* **Found by the browser test:** a test-order bug (leftover mock state), not a product bug. The CSP was verified to be enforced (an injected inline script is blocked and reported) while the app still works under it.
* **Found by rendering the docs:** a semicolon in the sequence diagram broke Mermaid parsing, which would have shown a broken diagram on GitHub.

## Iteration 8: Regression and packaging

Everything re-run from a clean state, and a from-scratch retrain compared with the committed model (identical probabilities). The packaged archive was extracted into a new folder and its suites re-run there.

## What has not been executed

These parts are written but could not be run where the project was built (package registries were not reachable, so FastAPI, SQLAlchemy, psycopg2 and Vite could not be installed). Run them locally or in CI:

* `backend/tests/test_api.py` and `backend/tests/test_database.py` (skipped automatically when the libraries are missing), and the wiring code in `app/main.py`, `app/routes.py`, `app/crud.py`, `app/database.py`
* a real `uvicorn` start-up and a connection through psycopg2
* `npm run build` (Vite); the browser test bundles the same source with esbuild instead
* the GitHub Actions workflow, the Render and Vercel deployments, and the live demo URL
