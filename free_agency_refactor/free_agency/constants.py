"""
Shared constants and configuration for the free agency environment.

Centralizing these two things — column layout and tunable parameters —
means changing "how big is the salary cap" or "which column is age"
happens in exactly one place instead of being hunted down across methods.
"""
from dataclasses import dataclass, field
import numpy as np


# --- Player matrix column layout ---------------------------------------
# self.players is an (n_players, 5) array. These names replace magic
# indices like `players[:, 1]` with `players[:, TEAM]`.
RATING = 0
AGE = 1
DRAFT_PICK_NUMBER = 2
IS_ROOKIE = 3
TEAM = 4
CONTRACT_LEN = 5
SALARY = 6
OFFERS = 7
POTENTIAL = 10000
BIRD_TEAM = 8
# RATING is TRUE talent theta (state-space model, useful_objects/talent_model.py). Agents never see it: they see
# BELIEF, the league's Kalman estimate of theta from simulated RAPM, and its variance BELIEF_VAR.
BELIEF = 9
BELIEF_VAR = 10
SEASON_POSS = 11     # possessions played so far this season (sets how noisy this season's RAPM is)

# ALWAYS REMEMBER TO UPDATE IF 
COLS = [RATING, AGE, DRAFT_PICK_NUMBER, IS_ROOKIE, TEAM, CONTRACT_LEN, SALARY, OFFERS, BIRD_TEAM,
        BELIEF, BELIEF_VAR, SEASON_POSS]
N_PLAYER_COLS = len(COLS)
# Columns of a player row the agents observe (free-agent market): RATING is replaced by BELIEF there, and the
# BELIEF / SEASON_POSS columns themselves are dropped.
OBS_PLAYER_COLS = [c for c in COLS if c not in (BELIEF, SEASON_POSS)]
N_OBS_PLAYER_COLS = len(OBS_PLAYER_COLS)

# Possessions a team plays per game. HEURISTIC: about 93 in our own play-by-play count (2006-18); a 38-minute
# starter then plays about 6,000 possessions a season, in line with the data.
POSS_PER_TEAM_GAME = 93


HISTORY_WINDOW = 3
CAP_HORIZON = 5


# LINEUP_A = np.array([35, 33, 33, 33, 30, 28, 17, 14, 9, 8])
# LINEUP_B = np.sort(LINEUP_A)
# LINEUP_C = np.array([38, 38, 36, 34, 33, 23, 20, 18, 0, 0])
# LINEUP_D = np.sort(LINEUP_C)


# LINEUP_A = LINEUP_A / np.sum(LINEUP_A)
# LINEUP_B = LINEUP_B / np.sum(LINEUP_B)
# LINEUP_C = LINEUP_C / np.sum(LINEUP_C)
# LINEUP_D = LINEUP_D / np.sum(LINEUP_D)

# LINEUP_OPTIONS = [
#     LINEUP_A, # "BALANCED WIN" 
#     LINEUP_B, # "BALANCED TANK" 
#     LINEUP_C, # "CONCENTRATED WIN"
#     LINEUP_D # "CONCENTRATED TANK"
# ]

MODEL_BEST_LINEUP = np.array([38, 36, 33, 30, 27, 23, 20, 16, 12, 5])
MODEL_BEST_LINEUP = MODEL_BEST_LINEUP / MODEL_BEST_LINEUP.sum()
MODEL_WORST_LINEUP = MODEL_BEST_LINEUP[::-1]

def lineup_interpolator(best_lineup, worst_lineup, weight):
    return best_lineup * weight + (1 - weight) * worst_lineup

WEIGHTS = np.linspace(0.0, 1.0, 21)
LINEUP_OPTIONS = []
for i, w in enumerate(WEIGHTS):
    lineup = lineup_interpolator(MODEL_BEST_LINEUP, MODEL_WORST_LINEUP, w)
    # lineup = lineup / lineup.sum()
    LINEUP_OPTIONS.append(lineup)

NUM_LINEUP_OPTIONS = len(LINEUP_OPTIONS)

FREE_AGENCY_PHASE = np.array([1, 0], dtype = np.int32)
RS_PHASE = np.array([0, 1], dtype = np.int32)


@dataclass
class LeagueConfig:
    n_teams: int = 30
    players_per_team: int = 10
    salary_cap: float = 100.0
    luxury_tax_threshold: float = 120.0
    n_seasons: int = 10

    history_window = HISTORY_WINDOW

    # Signing action space
    salary_ranges: np.ndarray = field(default_factory=lambda: np.array([1, 5, 10, 15, 20, 25, 30, 35]))
    # salary_ranges: np.ndarray = field(default_factory=lambda: np.arange(0, 35, 5))
    contract_lengths: np.ndarray = field(default_factory=lambda: np.arange(1, 6))
    # Contracts this long are only open to the team holding the player's Bird rights (incumbent advantage,
    # as in the NBA, where only the incumbent can offer the extra year)
    bird_only_length: int = 5

    # Rookie draft
    rookie_contract_len: int = 4
    rookie_salary: int = 5
    n_new_entrants_per_season: int = 60

    # Season simulation
    # season_noise_scale: float = 0.7

    # For cutting surplus players when drafting
    AGE_WEIGHT = 1.0
    RATING_WEIGHT = 1.2

    action_map_rs: np.ndarray = field(init=False, repr=False)

    @property
    def n_free_agents(self) -> int:
        return self.n_players - ((self.players_per_team // 2) * self.n_teams)

    def __post_init__(self):
        grid = np.mgrid[
            0:self.n_free_agents,
            0:len(self.salary_ranges),
            0:len(self.contract_lengths)
        ]

        self.action_map_rs = grid.reshape(3, -1).T

    @property
    def n_players(self) -> int:
        return round((self.n_teams * self.players_per_team) * 1.3)

    @property
    def n_free_agency_actions(self) -> int:
        return self.n_free_agents * len(self.salary_ranges) * len(self.contract_lengths)

    @property
    def n_lineup_options(self) -> int:
        return NUM_LINEUP_OPTIONS



