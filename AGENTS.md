## Important
This is a thesis project. As such, I have to be able to defend the ideas on my own. I abhor over engineering and prefer simple, robust solutions. Complexity comes only when necessary.

Before making changes, check with me first. 

## Preferences
I place a premium on simplicity. Aim always for simple code and only opt for complexity when absolutely necessary.

Before making decisions such as whether to implement heuristics or approximations, flag that in the code clearly and report to me. Do not move forward unless I permit it.

You can use SLURM commands to run jobs.

### Important
Challenge my thinking. You are not a simple programming tool, but also a thinking partner.

## Repo structure

The basic structure of the repository is laid down below. free_agency_refactor is a legacy name from when I rebuilt the basic environment, but it generally contains the environment and all code needed to run training and check performance later on. The initial_code folder is where I store my data science work concerning NBA and sports league data. That is, it is where I pull in data from the NBA and create reduced-form models, along with other explorations. 

> **WARNING**  
> Do not touch official_texts or project_diary. I do all the writing.

```
├── AGENTS.md
├── environment.yml
├── free_agency_refactor
│   ├── check_cuda.py
│   ├── continue_training.py
│   ├── continue_training.sh
│   ├── eval_latest_policy.py
│   ├── eval_scripts
│   ├── free_agency
│   ├── free_agency_env_win_pct.csv
│   ├── gather_data_run.sh
│   ├── generated_data
│   ├── generated_plots
│   ├── logs
│   ├── misc_tests
│   ├── multiple_trajectories.csv
│   ├── nba_sim.egg-info
│   ├── __pycache__
│   ├── pyproject.toml
│   ├── restart_checkpoint.py
│   ├── rllib_checkpoints
│   ├── run_training.sh
│   ├── sim_study
│   ├── test_trained_policy.py
│   ├── training_utils
│   └── train_parallel.py
├── free_agency_refactor.zip
├── initial_code
│   ├── basketball_sim_v0.ipynb
│   ├── basketball_sim_v0.py
│   ├── contract_data
│   ├── current_system_win_pct_series.csv
│   ├── download_data.py
│   ├── euroleague_data.csv
│   ├── euroleague.py
│   ├── free_agent_environment.py
│   ├── Interactive-1.ipynb
│   ├── moments_collection.py
│   ├── nba_rotations_19317498.out
│   ├── nba_rotations_analysis.py
│   ├── nba_rotations_collection.py
│   ├── nba_season_gini_coefficients.csv
│   ├── nba_team_historical_percentiles.csv
│   ├── nba_team_win_percentages.csv
│   ├── nhl_data.csv
│   ├── nhl.py
│   ├── old_system_win_pct_series.csv
│   ├── player_exit_model.py
│   ├── PlayerStatistics.csv
│   ├── processed_data
│   ├── __pycache__
│   ├── rapm_data
│   ├── rapm_regression.py
│   ├── results_player_exit
│   ├── results_rapm_reg
│   ├── rllib_checkpoints
│   ├── rllib_models_final
│   ├── r_scripts
│   ├── run_rotation_collection.sh
│   ├── samplers
│   ├── season_minute_files
│   ├── stan_scripts
│   ├── train.py
│   └── utils.py
├── official_texts
│   ├── appendix_distance_function.pdf
│   ├── appendix_distance_function.typ
│   ├── identification_moments.pdf
│   ├── identification_moments.typ
│   ├── model_summary.pdf
│   └── model_summary.typ
├── project_diary
│   ├── diary.typ
│   └── figs
└── README.md
```