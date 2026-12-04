# nba_thesis
The project aims to construct a simulation of NBA GM decisions, particularly pertaining to signing players and tanking within a season (resting good players to purposefully lose and get good draft picks). Agents learn through reinforcement learning, in what constitutes a multi-agent reinforcement learning problem.

Model parameters are estimated in one of two ways. Phenomena easily observed in data, such as player evolutions from year-to-year or player exits are modeled with reduced-form models. Deeper, structural parameters concerning utility are estimated through moment matching (work-in-progress).

For now, agent decision concern off-season signing of free agents and within-season playing decisions. Trades are not yet modeled but we aim to get there at some point. First, we want to make sure we get the existing mechanics right.

## Repository layout

| Folder | Contents |
|---|---|
| `initial_code/` | Data work: collecting NBA (and NHL/EuroLeague) data, processing it, and fitting the reduced-form models. See [initial_code/README.md](initial_code/README.md) for the pipeline |
| `free_agency_refactor/` | The simulation environment (`free_agency` package), training and evaluation scripts |
| `official_texts/`, `project_diary/` | Written work |

The reduced-form models in `initial_code/models/` save their fitted samplers to
`free_agency_refactor/free_agency/samplers/`, the only place the environment loads them from.
League data used for evaluation (e.g. historical win percentages) is read from
`initial_code/data/processed/`.

## Setup

```bash
conda env create -f environment.yml    # creates rl_thesis
conda activate rl_thesis
pip install -e free_agency_refactor    # package nba_sim, imported as free_agency
```

The editable install lets the model scripts in `initial_code/` import the same classes the
simulation uses.
