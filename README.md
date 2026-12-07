# KneeWS

KneeWS is a local research platform for **noise-aware weak supervision from multilingual radiology reports** in multi-label knee MRI analysis. It converts free-text clinical reports into calibrated four-state training targets (`present`, `absent`, `uncertain`, `unmentioned`) across 12 knee findings, trains a slot-attention classifier over frozen DINOv2 image embeddings, and serves the model in a web workspace alongside validation and omission-detection tools.

> **Research software only — not a medical device.** KneeWS is not clinically validated and must never be used alone for diagnosis or treatment decisions.

## Repository Layout

- `backend/` — FastAPI API (`app/main.py`), PostgreSQL job worker (`app/jobs.py`), Alembic migrations (`migrations/`), research pipeline (`app/research/`), and automated test suite (`tests/`).
- `web/` — Next.js + React + TypeScript interface (`app/`, `components/`) running on `http://127.0.0.1:3200` and proxying `/api/*` to FastAPI on `http://127.0.0.1:8200`.
- `scripts/` — Dev launcher (`dev.py`), Playwright UI smoke suite (`ui_smoke.mjs`), language-code audit (`audit_language_codes.py`), and result/table utilities.
- `.github/workflows/ci.yml` — GitHub Actions pipeline running backend unit tests, TypeScript checks, and the production web build.

Large or local-only directories (`data/`, `artifacts/`, `models/`, `docs/`, `.env`, `.venv*/`) are excluded via `.gitignore`.

## Prerequisites

- **Python 3.12** (the launcher looks for `.venv312/bin/python`)
- **Node.js 22+** and `npm`
- **PostgreSQL** (required to run the live app, job worker, and database integration tests)
- **Optional (for full-corpus pipeline stages):**
  - [Ollama](https://ollama.com/) serving `qwen3:8b` locally (`npm run dev -- model-server`)
  - Local RSNA Knee Abnormality Detection DICOM data under `data/rsna-knee-abnormality-detection` (see `download-rsna.sh`) and frozen encoder weights under `models/`

## Installation

1. **Configure environment variables:**

   ```bash
   cp .env.example .env
   ```

   Defaults in `.env.example` target `postgresql+psycopg://localhost/kneews`, Ollama on `http://127.0.0.1:11435` (`qwen3:8b`), and the web UI on `http://127.0.0.1:3200`.

2. **Install Python 3.12 dependencies:**

   ```bash
   python3.12 -m venv .venv312
   .venv312/bin/pip install -r backend/requirements.lock.txt
   ```

   Or with `uv`:

   ```bash
   uv venv .venv312 --python 3.12
   uv pip install --python .venv312/bin/python -r backend/requirements.lock.txt
   ```

3. **Install web dependencies (and Playwright browser if running UI checks):**

   ```bash
   cd web
   npm ci
   npx playwright install chromium   # needed only if Google Chrome is not installed
   cd ..
   ```

## Running the Application

Start PostgreSQL, then launch the API, background worker, and Next.js frontend together from the repository root:

```bash
npm run dev
```

`scripts/dev.py` runs Alembic database bootstrap (`python -m app.bootstrap`), starts FastAPI (`127.0.0.1:8200`), starts the job worker, and launches Next.js (`http://127.0.0.1:3200`).

## Running Tests

- **Backend unit tests (no database required; matches CI):**

  ```bash
  PYTHONPATH=backend .venv312/bin/python -m pytest backend/tests -v
  ```

  Database integration suites (`test_api_integration.py`, `test_experiment_integration.py`) are skipped automatically unless `KNEEWS_INTEGRATION=1` is set.

- **Full backend tests including PostgreSQL integration:**

  ```bash
  npm run dev -- test -v
  ```

- **Web typecheck and production build:**

  ```bash
  cd web
  npm run typecheck
  npm run build
  ```

- **Browser smoke tests (Playwright, 14 checks across Clinical, Overview, Study explorer, Validation, and Second look):**

  With the app running (`npm run dev`) and the synthetic UI fixture present:

  ```bash
  npm run dev -- ui-test
  ```

  If `/api/validation` or `/api/second-look` has no saved local experiment artifacts yet, `scripts/ui_smoke.mjs` verifies those screens with browser-only route fixtures without writing to the database. Set `KNEEWS_UI_CHANNEL` to override the browser channel (defaults to `chrome`, falling back to bundled Chromium).

## Research & Audit Scripts

- Run post-hoc research tasks against a completed experiment:

  ```bash
  npm run dev -- research <task> --source-experiment <experiment-id>
  ```

- Audit automatically detected training-report language codes against the local PostgreSQL database:

  ```bash
  PYTHONPATH=backend .venv312/bin/python scripts/audit_language_codes.py --csv language_audit.csv
  ```

- Export validation summary CSV tables from saved artifacts:

  ```bash
  PYTHONPATH=backend .venv312/bin/python scripts/export_validation_tables.py <experiment-id>
  ```
