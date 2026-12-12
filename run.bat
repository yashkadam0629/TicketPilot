@echo off
REM One-click start on Windows: creates a virtual env, trains the model once, starts the app.
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv
  call .venv\Scripts\activate
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate
)
if not exist models\tfidf_logreg.joblib python scripts\train.py --quick
start "" http://127.0.0.1:8000
uvicorn ticketpilot.api:app --port 8000
