## Predictive IT Maintenance for IT Systems

This repository contains an end-to-end prototype for predictive maintenance: a lightweight system that generates a synthetic dataset of IT metrics, trains a model to predict incidents within the next 24 hours for servers and network equipment, and exposes an interactive dashboard to explore risk scores and simulate scenarios.

## Purpose
- Provide a reproducible proof-of-concept for anticipating incidents and prioritizing maintenance actions.
- Demonstrate an end-to-end ML workflow (data → model → UI) that can be adapted to real monitoring data.

## Tech stack
- Python, Pandas, NumPy
- scikit-learn (RandomForest) and XGBoost (if available)
- joblib for model packaging
- Streamlit + Plotly for interactive dashboard

## Project layout
- `src/data_simulation.py` — generate a realistic synthetic dataset (metrics and labels)
- `src/preprocessing.py` — data cleaning pipeline
- `src/train.py` — model training, evaluation and best-model export
- `src/predict.py` — quick prediction helper for recent rows
- `src/run_all.py` — run the full pipeline (generate data, train model)
- `dashboard/app.py` — interactive Streamlit dashboard

## Quick start
1) Create and activate a Python virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

2) Generate the synthetic dataset and train the model (one-shot pipeline):

```powershell
python -m src.run_all
```

3) Run the interactive dashboard:

```powershell
streamlit run dashboard/app.py
```

## Useful commands

```powershell
# generate dataset only
python -m src.data_simulation --rows 12000 --seed 42

# train only
python -m src.train --input data/raw/simulated_metrics.csv --model-dir models

# predict last rows
python -m src.predict --rows 10
```

## Notes on results
- After training the best model is saved to `models/best_model.joblib` and training metadata (metrics, features) is stored in `models/metadata.json`.

## Data
The repository includes a synthetic dataset (`data/raw/simulated_metrics.csv`) with per-timestamp metrics: CPU, RAM, disk I/O, network latency, packet loss, temperature, error/warning counts, reboots, and a binary label `incident_next_24h` indicating whether an incident was simulated within the next 24 hours.

## How this is useful for a real context
- The prototype demonstrates the full workflow and artifacts required to move to production: data ingestion, preprocessing, model training & selection, model packaging and a run-time endpoint/dashboard. It is ready to be re-trained on real monitoring data from Prometheus/Influx/ELK.

## Prepare to push to GitHub
Run these commands from the project root to push to your repository (replace `<YOUR_GIT_URL>`):

```powershell
git init
git add .
git commit -m "Add predictive-maintenance prototype"
git branch -M main
git remote add origin <YOUR_GIT_URL>
git push -u origin main
```

If you want I can add a short `README-landing.md` or a one-line description for your GitHub profile page.
