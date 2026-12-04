# initial_code

Data work on NBA (and other league) data: data collection, reduced-form models, and the
fitted samplers used by the simulation environment in `free_agency_refactor/`.

## Setup

The model scripts import shared classes (`AgeDistribution`, `NextSeasonRAPMModel`,
`prepare_features`, the PMF helpers, `ExitFeatureBuilder`) from the simulation package, so the
simulation and the fitting code use the same code. Install it once, in editable mode, from the
repository root (the package is called `nba_sim`, and you import it as `free_agency`):

```bash
conda activate rl_thesis
pip install -e free_agency_refactor
```

## Layout

| Folder | Contents |
|---|---|
| `data/raw/` | Inputs as downloaded or scraped: `PlayerStatistics.csv`, `rapm_data/` (DARKO WOWY RAPM per season), `season_minute_files/`, `contracts/` (scraped contracts, options, waivers, plus cleaned snapshots) |
| `data/processed/` | Derived tables (`all_rapm_entries`, `lagged_ratings`, `player_exit_table`, `contract_data_merged_cleaned`, `exit_model_data`) and league-level series (NBA/NHL/EuroLeague standings, win-percentage series) |
| `data_collection/` | Scrapers and downloaders (`spotrac_utils.py` holds the shared Selenium helpers) |
| `processing/` | Turns raw data into the tables in `data/processed/`. Run once; models only read the outputs |
| `exploration/` | One-off analyses and notebooks |
| `models/` | Model-fitting scripts (Python), `r_scripts/` (cmdstanr), `stan_scripts/` |
| `results/` | Diagnostic plots and tables written by the model scripts |

Fitted samplers are written straight to `free_agency_refactor/free_agency/samplers/`,
which is the only folder the environment loads from.

## Pipeline order

1. `data_collection/`: `download_data.py`, `scrape_*.py`
2. `processing/`, in order:
   1. `look_at_nba_contracts.py`: raw contracts → `salary_snapshot.csv`
   2. `build_rapm_tables.py`: `all_rapm_entries`, `lagged_ratings`, `player_exit_table` (calls `nba_api`)
   3. `build_contract_table.py`: `contract_data_merged_cleaned`
   4. `build_exit_table.py`: `exit_model_data`
3. `models/` (any order, each writes its own samplers):
   - `fit_primitives.py`: rating KDEs, age distributions, draft-number and contract-year PMFs
   - `next_season_rapm.py`: next-season RAPM model
   - `contract_regression.py`: contract-length and salary random forests (run once per `TARGET`)
   - `player_exit_model.py`: player exit model
4. `models/r_scripts/`: Stan fits of the RAPM and exit models (results in `results/`)

## Data decisions to know about

- **Player names.** Every script that merges sources on names uses `normalise_text` from
  `processing/names.py`: lowercase, no accents, dots or apostrophes, and no "Jr."/"III"
  suffixes, plus a few hand-written substitutions for players spelled differently across sources.
- **Rookies and the 2006-07 season.** The data start in 2006-07, so "first season in the data"
  would flag established players (Tim Duncan, LeBron James) as 2006-07 rookies. The rookie split
  (`fit_primitives.py`) therefore drops 2006-07 after computing each player's first season. A
  veteran who missed all of 2006-07 and returns later is still counted as a rookie.
  `build_contract_table.py` defines rookies differently: no RAPM record before that season.
  Contracts start in 2012, so there are six seasons of history behind each one.
- **Where 2006-07 is kept or dropped.** `player_exit_table` keeps 2006-07, because exits only
  need a player's last season. `lagged_ratings` drops it, so there are no 2006-07 → 2007-08
  pairs. 2017-18 can never count as an exit, because the data end there.
- **`nba_api` is not fully consistent between calls.** Draft numbers of some undrafted players
  have come back as empty, `"Undrafted"` or `0` on different runs. Check `DRAFT_NUMBER` after
  rebuilding `all_rapm_entries`.

## Conventions

- Python scripts are run from their own folder, so their paths start with `../data/...`.
- R scripts are run from `$HOME`, so their paths start with `nba_thesis/initial_code/...`.
