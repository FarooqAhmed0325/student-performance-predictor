# Student Performance Predictor

**Live demo:** _not deployed yet._ Follow [Deployment](#deployment), then replace this line with your Vercel URL.
**API docs (Swagger UI):** `http://localhost:8000/docs` locally, `https://<your-api>.onrender.com/docs` once deployed.

A full-stack machine-learning app. Enter a student's **study hours**, **attendance** and **quiz marks**; a scikit-learn model predicts whether the student is **At-Risk**, **Average** or **Excellent**. Every prediction is logged to PostgreSQL.

> **Demo project.** The model is trained on **synthetic** data (no real student records were used), so its accuracy figures describe a made-up rule, not real students. Do not use it to make real decisions about people.

| Layer | Technology |
|---|---|
| Frontend | React 19, Vite, plain CSS (responsive, accessible) |
| API and inference | FastAPI, Pydantic v2, scikit-learn (`StandardScaler` + `RandomForestClassifier`) |
| Database | PostgreSQL via SQLAlchemy 2 (connection pooling) |
| Tests | pytest, Node test runner, Playwright (real browser) |
| Hosting (suggested) | Vercel (frontend), Render (API), Neon or Supabase (database) |

## Architecture

```mermaid
flowchart LR
    subgraph client["1. Client tier (Vercel / Netlify)"]
        direction TB
        user([User's browser])
        react["React app<br/>PredictionForm, ResultCard, ErrorAlert"]
        user --- react
    end

    subgraph app["2. Application and inference tier (Render)"]
        direction TB
        api["FastAPI<br/>POST /predict<br/>(CORS, size and rate limits)"]
        val["Pydantic validation<br/>422 on bad input"]
        ml["scaler.pkl then model.pkl<br/>loaded once at startup"]
        store["PredictionStore<br/>background task"]
        api --> val --> ml
        api -.-> store
    end

    subgraph data["3. Data tier (Neon / Supabase / Render)"]
        pg[("PostgreSQL<br/>prediction_logs")]
    end

    react == "JSON over HTTPS" ==> api
    api == "prediction JSON" ==> react
    store -- "SQLAlchemy pool" --> pg
```

(Static copy: [docs/architecture.png](docs/architecture.png).)

**Request cycle:** the user submits the form → React validates and sends a JSON `POST /predict` → FastAPI applies CORS, size and rate limits, then Pydantic validation → the features go through `scaler.transform` and the model → FastAPI returns the prediction → React shows it. **After** the response is sent, a background task saves the input and prediction to PostgreSQL, so the user never waits for the database. See the full [sequence diagram](docs/request-flow.png).

## Repository layout

```text
.
├── model_training/              # Phase 1: data, training, notebook
│   ├── dataset.py               #   synthetic data generator + validation
│   ├── modeling.py              #   split, cross-validation, evaluation, export
│   ├── train.py                 #   command line: trains and writes backend/artifacts/
│   ├── student_performance_training.ipynb   # executed notebook with outputs
│   ├── data/students_synthetic.csv
│   └── tests/
├── backend/                     # Phases 2-3: FastAPI + PostgreSQL
│   ├── app/                     #   config, schemas, ml, routes, middleware, store, models, crud
│   ├── artifacts/               #   model.pkl, scaler.pkl, metadata.json (committed on purpose)
│   ├── sql/                     #   schema.sql and verify_schema.sh
│   ├── tests/
│   └── main.py                  #   `uvicorn main:app` shim
├── frontend/                    # Phase 4: React app
│   ├── src/                     #   components, hooks, lib
│   ├── tests/                   #   unit tests
│   ├── e2e/                     #   real-browser test with a mock API
│   └── vercel.json              #   build settings + security headers (CSP)
├── docs/                        # diagrams
├── render.yaml                  # Render blueprint for the API
└── .github/workflows/ci.yml     # CI: all test suites
```

## Local setup

**Prerequisites:** Git, Python 3.13 (the version the model was trained and tested with), Node.js 22, and PostgreSQL 16 (or Docker).

### 1. Clone

```bash
git clone <your-repo-url> student-performance-predictor
cd student-performance-predictor
```

### 2. Database

Either run PostgreSQL in Docker:

```bash
docker run -d --name student-pg -p 5432:5432 \
  -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=student_predictor postgres:16
```

or use a PostgreSQL you installed yourself and create the database:

```bash
createdb -U postgres student_predictor
```

The API creates the `prediction_logs` table by itself on startup. The reference SQL is in [`backend/sql/schema.sql`](backend/sql/schema.sql).

### 3. Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
cp .env.example .env                 # Windows: copy .env.example .env   (then edit DATABASE_URL if needed)
uvicorn app.main:app --reload --env-file .env
```

Check it: <http://localhost:8000/health> should answer `{"status":"ok","model_loaded":true,...}`, and <http://localhost:8000/docs> shows the interactive Swagger UI. Try it from a second terminal:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"study_hours": 6.5, "attendance": 92, "quiz_marks": 81}'
```

### 4. Frontend

```bash
cd frontend
cp .env.example .env                 # VITE_API_URL=http://localhost:8000
npm install
npm run dev                          # opens http://localhost:5173
```

The browser will only be allowed to call the API from origins listed in `CORS_ORIGINS` (default: `http://localhost:5173`).

### 5. Look at the data in PostgreSQL

```bash
psql postgresql://postgres:postgres@localhost:5432/student_predictor \
  -c "SELECT * FROM prediction_logs ORDER BY id DESC LIMIT 5;"
```

## Retraining the model

```bash
cd model_training
pip install -r requirements.txt
python train.py                      # writes ../backend/artifacts/{model.pkl, scaler.pkl, metadata.json}
python train.py --data my_students.csv   # your own CSV (same columns), validated before training
jupyter lab student_performance_training.ipynb   # the same workflow, step by step, with charts
```

What the pipeline does: validates the data, makes a stratified train/test split, compares a baseline, Logistic Regression and Random Forest with 5-fold cross-validation (the scaler sits **inside** each pipeline, so there is no data leakage), evaluates the winner **once** on the held-out test set (accuracy, precision, recall, F1, confusion matrix), refuses to export a model that does not clearly beat the baseline, and writes the artifacts with SHA-256 checksums. The backend verifies those checksums, the feature order and the class order when it starts, and refuses to boot on a mismatch.

Retrain with the **same scikit-learn version** the backend uses (pinned in both `requirements.txt` files). `model.pkl` is a Python pickle: only load files you produced yourself.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/predict` | Predict the category for one student |
| `GET` | `/health` | Liveness: is the API up and the model loaded (does not touch the database) |
| `GET` | `/health/db` | Readiness: can the API reach PostgreSQL (`503` if not) |
| `GET` | `/docs` | Interactive Swagger UI (OpenAPI schema at `/openapi.json`) |

**Request** (all three fields required, JSON numbers only):

| Field | Type | Allowed range |
|---|---|---|
| `study_hours` | float | 0 to 24 |
| `attendance` | float | 0 to 100 |
| `quiz_marks` | float | 0 to 100 |

**Response `200`:**

```json
{
  "prediction": "Excellent",
  "confidence": 0.91,
  "probabilities": {"At-Risk": 0.0, "Average": 0.09, "Excellent": 0.91}
}
```

**Errors** (the body is always `{"detail": ...}`):

| Status | When |
|---|---|
| `422` | A field is missing, out of range, not a number (strings such as `"5"`, `true`, `null`, `NaN` are rejected), or unknown. `detail` lists each problem with its field. |
| `413` | Request body larger than `MAX_BODY_BYTES` (default 4096). |
| `429` | More than `RATE_LIMIT_PER_MINUTE` (default 60) predictions per minute from one IP. `Retry-After` header says when to retry. |
| `500` | The model failed. The message is generic; details go to the server log only. |

## Configuration (backend environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | _required_ | PostgreSQL URL. `postgres://` and `postgresql://` are accepted. Add `?sslmode=require` for Neon/Supabase. |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated exact frontend origins. `*` is refused. |
| `CORS_ORIGIN_REGEX` | none | Optional extra origins (for example Vercel preview URLs). |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-IP limit on `POST /predict`; `0` disables it. |
| `MAX_BODY_BYTES` | `4096` | Maximum request body; `0` disables it. |
| `DB_POOL_SIZE` / `DB_MAX_OVERFLOW` | `5` / `10` | Connection pool size and burst capacity. |
| `DB_POOL_TIMEOUT` / `DB_POOL_RECYCLE` | `30` / `1800` | Seconds to wait for a free connection / recycle age. |
| `DB_CONNECT_TIMEOUT` | `10` | Seconds before giving up on an unreachable database. |
| `DB_WRITE_COOLDOWN` | `30` | After a failed log write, skip the database for this many seconds. |
| `ARTIFACTS_DIR` | `backend/artifacts` | Where `model.pkl`, `scaler.pkl`, `metadata.json` live. |
| `LOG_LEVEL` | `INFO` | Python log level. |

Frontend: `VITE_API_URL` (build-time, public). **Never put secrets in `VITE_` variables.**

## Testing

```bash
# ML pipeline (data, split, no-leakage checks, export, quality gate)
cd model_training && python -m pytest -q

# Backend (schemas, config, model service, middleware, store, API with TestClient, database)
cd backend && python -m pytest -q -rs
#   optional, against a real PostgreSQL:  TEST_DATABASE_URL=postgresql://... python -m pytest -q
#   check the SQL schema on a real server: ./sql/verify_schema.sh "postgresql://..."   (needs bash + psql)

# Frontend unit tests and a real-browser end-to-end test (Chromium via Playwright)
cd frontend && npm test
cd frontend && npx playwright install chromium && npm run e2e
#   E2E_API_URL=http://localhost:8000 npm run e2e  runs the happy-path scenarios against your real API
```

The API tests required by the project brief are in `backend/tests/test_api.py`: a valid payload, invalid payloads (Pydantic returns `422`), edge cases (all zeros, upper bounds), a model failure (safe `500`), CORS, and database-failure behaviour. `.github/workflows/ci.yml` runs every suite, plus the SQL schema check on a PostgreSQL service container. It has not run yet; it starts working as soon as the repository is on GitHub.

## Deployment

Do these in order: **database → API → frontend → back to the API to allow the frontend's URL.**

1. **Database (Neon or Supabase; Render Postgres also works).** Create a PostgreSQL project and copy the connection string (URI). If it does not already contain `sslmode=require`, add `?sslmode=require`. Optionally run `./backend/sql/verify_schema.sh "<uri>"`; it uses a temporary schema and never touches real data.
2. **API on Render.** New → Blueprint, pick this repository (it reads [`render.yaml`](render.yaml)), or create a Web Service manually with root directory `backend`, build command `pip install -r requirements.txt`, and start command
   `uvicorn main:app --host 0.0.0.0 --port $PORT --proxy-headers --forwarded-allow-ips='*'`
   (Render sets `PORT`, 10000 by default). Set `DATABASE_URL` to the string from step 1. Set `PYTHON_VERSION` to a 3.13.x release that Render supports. The `--proxy-headers` flags make the rate limiter see each visitor's real IP; without them everyone shares Render's proxy address. Open `https://<service>.onrender.com/health` to confirm.
3. **Frontend on Vercel (or Netlify).** Import the repository, set the root directory to `frontend` (build command `npm run build`, output `dist`; [`vercel.json`](frontend/vercel.json) already says so), and set the environment variable `VITE_API_URL=https://<service>.onrender.com`. It also sends security headers including a Content-Security-Policy. The policy allows API calls to any `https:` origin; for stricter hosting replace `https:` in `connect-src` with your API's exact origin.
4. **Allow the frontend.** On Render set `CORS_ORIGINS=https://<your-app>.vercel.app` and redeploy the API. Without this the browser blocks every call.
5. Put the Vercel URL at the top of this README.

Free tiers sleep when idle: the first request after a pause can take up to a minute (the UI shows a notice after 5 seconds).

## Design decisions (and where this deliberately differs from the brief)

* **`lifespan` instead of `@app.on_event("startup")`.** `on_event` is deprecated in FastAPI; `lifespan` does the same job (the model and scaler load exactly once at startup) and also handles shutdown cleanly.
* **One model call, not two.** The label comes from `predict_proba` (argmax), which is exactly what `model.predict` returns for these models; this gives probabilities for free and halves inference time (about 10 ms instead of 20 ms). A test compares it with `model.predict` directly so the shortcut cannot silently drift.
* **Strict input validation.** JSON numbers only (`"5"`, `true`, `null`, `NaN` rejected) and unknown fields rejected, on top of the 0-24 / 0-100 ranges. The frontend repeats the checks for instant feedback; the backend is the source of truth; the database `CHECK` constraints are the last line of defence.
* **Logging never blocks or breaks a prediction.** It runs as a background task, creates the table lazily if the database was down at startup, and pauses writes for a while after a failure so an outage cannot exhaust the server's worker threads.
* **Middleware order matters.** CORS is the outermost layer so even `413`/`429` responses carry CORS headers; otherwise the browser would hide them and show "Service temporarily unavailable" instead of the real reason.
* **`model.pkl` is committed** (1.7 MB) because the API needs it at startup. For bigger models use object storage or a model registry.

## Security notes

* Secrets only via environment variables; `.env` is git-ignored.
* Pickle files execute code when loaded. Only load artifacts you trained. Checksums protect against corruption and mix-ups, **not** against an attacker who can edit `metadata.json` too.
* The rate limiter is in-memory and per process (see the docstring in `backend/app/middleware.py` for its limits). For a real deployment use your platform's or a shared (for example Redis) limiter.
* The API has **no authentication**: anyone who finds the URL can request predictions (rate limited). Add authentication before storing or exposing anything sensitive.
* Prediction inputs are stored without any user identifier. Still, treat the table as personal data in any real use.

## Known limitations and next steps

* Synthetic data: replace it with real, consented data, then revisit class balance, leakage, calibration and fairness.
* The `prediction_logs` table holds inputs and predictions but **not true outcomes**, so it cannot be used for retraining until a feedback mechanism adds real labels.
* `create_all` creates the table but does not migrate schema changes; add Alembic for evolving schemas.
* Add authentication, a shared rate limiter, structured logging and monitoring (error rate, latency, input drift) before calling it production-ready.
* Commit `package-lock.json` after your first `npm install`, and consider pinning exact backend versions with `pip freeze` once your environment works.
