# Common Run Moments Modeling

Finds which players make forward runs in the moments when a run is usually made.

For every player possession in 20 SkillCorner open-data matches, each off-ball attacker gets a snapshot of the tracking data at the middle of the possession. A gradient-boosted classifier predicts whether that player makes a forward run (run ahead of the ball or in behind). "Common run moments" are the snapshots with a high predicted run probability. For each player, the actual runs in those moments are compared with the expected count, alongside the expected threat of the runs they made.

## Files

- `forward_run_analysis.ipynb`: the full analysis, with saved outputs.
- `run_opportunities.py`: downloads SkillCorner open data and builds the possession-midpoint snapshots.
- `forward_run_model.py`: fits and evaluates the run model on held-out matches.
- `player_common_runs.py`: sets common-moment thresholds and summarizes players.
- `results/forward_run_analysis/`: the fitted model, metrics, calibration plot, and player summary.

## Running it

Use Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name common-runs --display-name "Common Runs (Python 3.12)"
```

Open `forward_run_analysis.ipynb` from the repository root, select the kernel, and run all cells.

The first run downloads about 2 GB of tracking and event data from [SkillCorner's open-data repository](https://github.com/SkillCorner/opendata) into `data/`, which is not committed. Snapshot building and model fitting take a while. Later runs reuse the local caches.
