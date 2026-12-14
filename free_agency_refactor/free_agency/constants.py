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
# Player random effect (talent_model.py, 2026-12-11): MU is the TRUE permanent level; the belief about it is
# BELIEF_MU (mean), BELIEF_MU_VAR (variance) and BELIEF_COV (cov with theta). Agents never see these columns.
MU = 12
BELIEF_MU = 13
BELIEF_MU_VAR = 14
BELIEF_COV = 15
BELIEF_COLS = [BELIEF, BELIEF_MU, BELIEF_VAR, BELIEF_MU_VAR, BELIEF_COV]   # talent_model belief tuple order
# Restricted free agency (2026-12-14): 1 for a first-round pick from his rookie contract until he signs his next
# contract, is cut, or ends a free agency unsigned (contracts.resolve_offers). OBSERVED by the agents.
RFA_ELIGIBLE = 16
# Persistent player id (2026-12-14): unique within an episode, assigned when a player is created (state.assign_uids).
# Rows of `players` are reused for new people; the id is not. For evaluation logging only: NOT observed by the agents.
PLAYER_UID = 17

# ALWAYS REMEMBER TO UPDATE IF 
COLS = [RATING, AGE, DRAFT_PICK_NUMBER, IS_ROOKIE, TEAM, CONTRACT_LEN, SALARY, OFFERS, BIRD_TEAM,
        BELIEF, BELIEF_VAR, SEASON_POSS, MU, BELIEF_MU, BELIEF_MU_VAR, BELIEF_COV, RFA_ELIGIBLE, PLAYER_UID]
assert COLS == list(range(len(COLS))), "column ids must be 0..n-1"
N_PLAYER_COLS = len(COLS)
# Columns of a player row the agents observe (free-agent market): RATING is replaced by BELIEF there, and the
# BELIEF / SEASON_POSS columns, the random-effect columns and the persistent id are dropped.
OBS_PLAYER_COLS = [c for c in COLS if c not in (BELIEF, SEASON_POSS, MU, BELIEF_MU, BELIEF_MU_VAR, BELIEF_COV,
                                                PLAYER_UID)]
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

# Roster slots per team (2026-12-11: 15, as in the NBA).
# Best lineup = season-level mean share of team minutes by within-team rank, 2006-07..2017-18, top 15 renormalised
# (initial_code/models/fit_lineup_weights.py; minutes per game out of 240: 33.6, 30.7, ..., 3.3, 2.2).
# It replaced per-game median minutes for 10 slots (38, 36, ..., 5), which gave slots 11-15 zero minutes: a slot is
# a season-long role, and over a season the bench plays through injuries, rest and trades.
# The worst lineup is the best one reversed over all 15 slots. Every option sums to 1 (= 240 minutes per game).
ROSTER_SLOTS = 15
MODEL_BEST_LINEUP = np.array([0.14012, 0.12771, 0.1163, 0.10585, 0.09453, 0.08303, 0.07255, 0.06263, 0.05193,
                              0.04204, 0.0339, 0.02655, 0.01983, 0.01386, 0.00915])
MODEL_BEST_LINEUP = MODEL_BEST_LINEUP / MODEL_BEST_LINEUP.sum()      # removes rounding only (sum is 1.00000)
assert len(MODEL_BEST_LINEUP) == ROSTER_SLOTS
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
    players_per_team: int = ROSTER_SLOTS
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
    # Minimum-salary contracts last at most this many seasons (user decision 2026-12-13; NBA rule: the minimum
    # salary exception allows at most 2 years). Real minimum deals average 2.1 years; the sim's were 4.1.
    min_salary_max_length: int = 2

    # Rookie draft
    rookie_contract_len: int = 4
    rookie_salary: int = 5
    draft_horizon: int = 6   # seasons of expected talent the draft board sums (player_lifecycle.draft_value)
    n_new_entrants_per_season: int = 60

    # Start of an episode (state.initial_endowment): players handed out per team IN EXPECTATION (multinomial over
    # teams, redrawn if a team would exceed its roster). Was players_per_team // 2 = 7 until 2026-12-11.
    initial_players_per_team: int = 10
    # Slots in the free-agent market (the action space and the policy network depend on it). Kept at 240, its value
    # before 2026-12-11 (= 450 - 7 * 30), now decoupled from the initial endowment.
    free_agent_market_size: int = 240
    # Players beyond the 450 roster slots (2026-12-11, user decision): a pool of at least 30 unsigned free agents.
    # The data have 441-492 players who played per season. Without it the draft could fail to find room when few
    # contracts expired (ENV_RECORD section 11.6).
    unsigned_headroom: int = 30

    # Season simulation
    # season_noise_scale: float = 0.7

    # For cutting surplus players when drafting
    AGE_WEIGHT = 1.0
    RATING_WEIGHT = 1.2

    action_map_rs: np.ndarray = field(init=False, repr=False)

    @property
    def n_free_agents(self) -> int:
        return self.free_agent_market_size

    def __post_init__(self):
        assert self.players_per_team == ROSTER_SLOTS, "lineups are defined for ROSTER_SLOTS slots"
        grid = np.mgrid[
            0:self.n_free_agents,
            0:len(self.salary_ranges),
            0:len(self.contract_lengths)
        ]

        self.action_map_rs = grid.reshape(3, -1).T

    @property
    def n_players(self) -> int:
        # Roster slots plus a small unsigned pool (unsigned_headroom). Free agency ends only when every roster is
        # full (contracts.make_action_mask_free_agency, env._league_ready), so at least unsigned_headroom players are
        # free agents at every season end and the draft can always make room (player_lifecycle.churn_player_pool).
        return self.n_teams * self.players_per_team + self.unsigned_headroom

    @property
    def n_free_agency_actions(self) -> int:
        return self.n_free_agents * len(self.salary_ranges) * len(self.contract_lengths)

    @property
    def n_lineup_options(self) -> int:
        return NUM_LINEUP_OPTIONS



