# Fantasy Football WR Projections

This CS 4824 project predicts NFL wide receivers' PPR fantasy points per game. It builds player-season features from 2016–2025 stats and roster data, then compares XGBoost and TabPFN against a previous-season baseline.

## Getting started

Use Python 3.12 and an internet connection. The notebook downloads data from nflverse through `nflreadpy`; TabPFN also asks for a `TABPFN_TOKEN` when it runs.

```bash
git clone https://github.com/andrew-ranucci/CS_4824_Project.git
cd CS_4824_Project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

On Windows, activate the environment with `.venv\Scripts\activate`. Open `nfl_data_read.ipynb` and run its cells in order. The full run includes model tuning and repeated training, so it can take a while.

## What it does

The notebook combines receiving history, player details, and opening-season roster information into one row per receiver and prediction season. It tunes both models on 2021–2024 seasons, retrains on prior seasons to evaluate 2018–2025, and makes 2026 predictions. The 2026 evaluation uses actual results only through Week 11, so those results are partial-season comparisons.

Running it writes `seasonal_predictions.csv`, `seasonal_runtime.csv`, `top_player_predictions.csv`, and `seasonal_mae.png`. It also plots breakout and decline accuracy. `ff_project.py` is a separate Python export of an earlier modeling workflow; `nfl_data_read_old.ipynb` is an older notebook.
