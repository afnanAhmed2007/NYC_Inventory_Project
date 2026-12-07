# NYC street-maintenance pipeline

CS 210 data-management project. It loads NYC 311 street-maintenance requests, community-district population, borough pavement ratings, and Central Park weather into SQLite, trains two prediction models, and opens a Streamlit page of the results.

## What you need

- Python 3.10+
- `pdftotext` from Poppler (used once to read the census PDF in `reference/`)

On macOS with Homebrew:

```bash
brew install poppler
```

## Setup

From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Build the database

```bash
python3 pipeline.py
```

The first run downloads about 1.06 million 311 requests plus pavement, districts, and weather. That can take a while. Later runs reuse the cached files under `data/` (`requests311_*.csv`, `pavement_*.csv`, `weather.json`, `districts.geojson`, `population.txt`).

When it finishes you get:

- `data/nyc_infrastructure.sqlite` — the database
- Tables from `schema.sql`, including the weekly forecast and past-due scores

`data/` is gitignored. Bulk downloads and the SQLite file are not committed.

## Open the charts

With the database already built:

```bash
python3 -m streamlit run app.py
```

Then open the Local URL Streamlit prints (usually `http://localhost:8501`).

The page shows request totals, which models won, actual vs predicted counts for one district, next week's forecast by district, and citywide charts for volume, past-due share, pavement, close times, and came-back requests.

## Pipeline steps

`pipeline.py` runs four stages:

1. `load_sources` — download or reuse the source files
2. `clean_sources` — clean the tables in memory
3. `push_database` — create the SQLite file from `schema.sql` and insert the data
4. `train_models` — fit the weekly-count and past-due models and write the result tables

`pipeline.ipynb` is the same data pipeline split into notebook cells. The models and Streamlit page live in `pipeline.py` and `app.py`.

## Models in short

The last 12 finished weeks are the holdout.

- **Weekly counts:** last year's count vs Poisson regression vs gradient boosting. The winner (lowest MAE) is saved in `load_forecast`.
- **Past due:** each complaint group's historical rate vs logistic regression vs gradient boosting. The winner (highest average precision) is saved in `unfixed_score`.

A request is past due when it closes after its due date, or after 14 days when no due date is present. Came back means the same complaint group returned to the same cross streets within 90 days of an earlier close.
