"""
LeagueState: the single object that carries everything the env would
otherwise scatter across self.players / self.teams / self.team_salaries /
self.team_win_pct / self.team_has_history.

Bundling these together makes the data flow explicit: any function that
needs to read or mutate league data takes a LeagueState, full stop. No more
guessing which of five parallel self.* dicts a given method touches.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy import stats
import pickle
import sys

from .constants import (LeagueConfig, 
                        RATING, TEAM, AGE, CONTRACT_LEN,
                        SALARY, OFFERS, POTENTIAL, 
                        IS_ROOKIE, DRAFT_PICK_NUMBER, 
                        BIRD_TEAM, BELIEF, BELIEF_VAR, MODEL_BEST_LINEUP, N_PLAYER_COLS, MU, BELIEF_MU,
                        BELIEF_MU_VAR, BELIEF_COV, RFA_ELIGIBLE, PLAYER_UID)

from .useful_objects.age_distribution import AgeDistribution
from .useful_objects.pmf_sampling import load_pmf, sample_pmf
from .useful_objects.player_models import RFSampler
from .useful_objects import talent_model
from pathlib import Path
#%%
### Loading samplers
# Paths
# Resolves to /d/hpc/home/cs67685/nba_thesis/free_agency_refactor/free_agency/samplers
# regardless of where bash, Jupyter, or Ray workers run from
PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLER_PATH = PROJECT_ROOT / "samplers"

VET_AGE_PATH = f"{SAMPLER_PATH}/primitives/vet_age_distribution.json"
ROOKIE_AGE_PATH = f"{SAMPLER_PATH}/primitives/rookie_age_distribution.json"
UNDRAFTED_AGE_PATH = f"{SAMPLER_PATH}/primitives/undrafted_age_distribution.json"   # state_space_re.py

DRAFT_NUM_SAMP = f"{SAMPLER_PATH}/draft_number_dist.json"
ORIGINAL_CONTRACT_LENGTH_PATH = f"{SAMPLER_PATH}/year_of_contract_collapse_dist.json"

# Age
age_all_samp = AgeDistribution.load(VET_AGE_PATH)
age_rookies_samp = AgeDistribution.load(ROOKIE_AGE_PATH)
age_undrafted_samp = AgeDistribution.load(UNDRAFTED_AGE_PATH)

# Ratings: true talent theta and the league's belief come from useful_objects/talent_model.py

# DRAFT NUMBER
draft_num_obj = load_pmf(DRAFT_NUM_SAMP)

# ORIGINAL CONTRACT LENGTH
orig_contr_obj = load_pmf(ORIGINAL_CONTRACT_LENGTH_PATH)

# 
contract_sampler = RFSampler(f"{SAMPLER_PATH}/rf_contract_yrs_remaining",
                             f"{SAMPLER_PATH}/preprocessing_collapse_years.json")
salary_sampler = RFSampler(f"{SAMPLER_PATH}/rf_salary_category",
                           f"{SAMPLER_PATH}/preprocessing_salary_category.json")
SIM_SEASON = 2017

# To-be-deleted soon (still needed in some parts of the system)
RATING_LOC = 0.5
RATING_SHAPE = 1
POTENTIAL_SHAPE = 0.6

#%%

@dataclass
class LeagueState:
    players: np.ndarray
    teams: dict[str, np.ndarray]
    team_lineups: dict[str, np.ndarray]
    team_adj_rating: dict[str, float]
    team_salaries: dict[str, float]
    team_win_pct: dict[str, float]
    team_has_history: dict[str, float]
    team_win_pct_history: dict[str, np.ndarray]   # NEW: fixed shape (K,) per agent
    team_rating_history: dict[str, np.ndarray]    # NEW: fixed shape (K,) per agent
    team_pct_played : dict[str, float]

    offer_player: np.ndarray
    offer_salary_idx: np.ndarray
    offer_length_idx: np.ndarray

    phase: np.ndarray

    # Built by rosters.rebuild_rosters in the same slot order as `teams` (players ordered by BELIEF):
    teams_belief: dict[str, np.ndarray] = field(default_factory=dict)      # what agents observe
    team_player_ids: dict[str, np.ndarray] = field(default_factory=dict)   # row of each slot in `players`
    # Exclusive rights to sign a second-round pick during his draft offseason: 1-indexed team id per row of
    # `players` (0 = none). Kept outside `players` so observation shapes are unchanged.
    draft_rights: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # Pending offer sheets (Bird matching, 2026-12-13): 1-indexed id of the rival team whose winning offer awaits the
    # Bird holder's match decision, per row of `players` (0 = none). The sheet's terms sit in the player's
    # CONTRACT_LEN / SALARY while he is still a free agent (contracts.resolve_offers / resolve_matches).
    sheet_team: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # Next persistent player id (PLAYER_UID) to hand out; ids are unique within an episode.
    next_uid: int = 0
    # Last offseason's turnover (player_lifecycle.churn_player_pool): exits, undrafted entrants, forced-out free agents
    turnover_log: dict = field(default_factory=dict)
    # Simulated RAPM of the season just played, per row of `players` (NaN = did not play), set by
    # player_lifecycle.observe_season before retirements. Diagnostics only (eval rollout): kept outside `players`,
    # so agents never observe it and observation shapes are unchanged.
    season_rapm: np.ndarray = field(default_factory=lambda: np.zeros(0))


def new_league_state(config: LeagueConfig, possible_agents: list[str]) -> LeagueState:
    vet_players = _generate_players(config.n_players - 60, type = "vet")
    rookie_players = _generate_players(60, type = "rookies", impute_draft_num_rookies=True)

    players = np.concat([vet_players, rookie_players])
    players = players[players[:, RATING].argsort()][::-1] # Sort by rating

    teams = {agent: np.zeros(config.players_per_team) for agent in possible_agents}
    team_lineups = {agent: MODEL_BEST_LINEUP for agent in possible_agents}
    team_adj_rating = {agent : teams[agent] @ team_lineups[agent] for agent in possible_agents}
    team_salaries = {agent: 0.0 for agent in possible_agents}
    team_win_pct = {agent: 0.5 for agent in possible_agents}
    team_has_history = {agent: 0.0 for agent in possible_agents}
    # The league starts with a full window of PAST seasons, drawn, so that nothing in the observation marks the
    # start of an episode (an empty window told the policy which season it was in; ENV_RECORD section 9).
    # HEURISTIC: iid draws, not estimated. Win pct ~ Beta(4, 4) (sd 0.167; simulated win pct sd 0.161).
    # Team rating (sum of the roster's beliefs) ~ N(5.5, 3.8^2): mean and sd of full-roster belief sums in the
    # 26_12_08 eval, seasons 3+. Ignores the real link of past seasons to the current roster (serial corr ~0.6)
    # and between win pct and rating.
    K = config.history_window
    team_win_pct_history = {agent: np.random.beta(4.0, 4.0, K).astype(np.float32) for agent in possible_agents}
    team_rating_history = {agent: np.random.normal(5.5, 3.8, K).astype(np.float32) for agent in possible_agents}
    team_pct_played = {agent : 0.0 for agent in possible_agents}

    offer_player = -np.ones(config.n_teams, dtype=np.int64)
    offer_salary_idx = -np.ones(config.n_teams, dtype=np.int64)
    offer_length_idx = -np.ones(config.n_teams, dtype=np.int64)

    phase = np.array([1, 0], dtype = np.int32)
    state = LeagueState(
        players, teams, team_lineups, team_adj_rating, team_salaries, team_win_pct, team_has_history,
        team_win_pct_history, team_rating_history, team_pct_played,
        offer_player, offer_salary_idx, offer_length_idx, 
        phase,
        teams_belief={agent: np.zeros(config.players_per_team) for agent in possible_agents},
        team_player_ids={agent: -np.ones(config.players_per_team, dtype=np.int64) for agent in possible_agents},
        draft_rights=np.zeros(len(players), dtype=np.int64),
        sheet_team=np.zeros(len(players), dtype=np.int64),
    )
    assign_uids(state, np.arange(len(players)))
    return state


def assign_uids(state: LeagueState, rows) -> None:
    """Give the new people now in `rows` fresh persistent ids (PLAYER_UID) and clear their RFA flag. Call whenever
    rows of `players` are filled with new people. Initial-league players are never flagged RFA_ELIGIBLE
    (HEURISTIC: the endowment does not record which contracts are rookie deals)."""
    rows = np.asarray(rows, dtype=np.int64)
    state.players[rows, PLAYER_UID] = state.next_uid + np.arange(len(rows))
    state.players[rows, RFA_ELIGIBLE] = 0.0
    state.next_uid += len(rows)


def record_season_history(league: LeagueState, agent: str, win_pct: float, team_rating: float) -> None:
    """Shift the fixed-size window left and drop the new value in the last slot.
    Called once per agent per season — not per step — so np.roll's allocation
    cost here is irrelevant."""
    league.team_win_pct_history[agent] = np.roll(league.team_win_pct_history[agent], -1)
    league.team_win_pct_history[agent][-1] = win_pct

    league.team_rating_history[agent] = np.roll(league.team_rating_history[agent], -1)
    league.team_rating_history[agent][-1] = team_rating

    league.team_has_history[agent] = 1.0

def _generate_players(n_players: int,
                      type = "vet", impute_draft_num_rookies = False) -> np.ndarray:
    """New player rows. type: "vet" (initial league), "rookie" (drafted), "undrafted" (replacement players,
    state_space_re.py's undrafted-entrant prior; draft number 61 = undrafted, as in the data)."""
    zero_array = np.zeros(n_players) # Used for teams, contract_lens, salaries, and offers
    # NOTE: ages and talent are drawn independently for veterans (as with the old rating samplers).
    if (type == "vet") | (type == "vets"):
        ages = age_all_samp.sample(n_players)
        ratings, mu, belief = talent_model.sample_vets(n_players, np.random)
        draft_pick_number = sample_pmf(draft_num_obj, n_players)
        is_rookie = np.zeros_like(ratings)
    elif (type == "rookie") | (type == "rookies"):
        ages = age_rookies_samp.sample(n_players)
        ratings, mu, belief = talent_model.sample_rookies(ages, np.random)
        if impute_draft_num_rookies:
            draft_pick_number = np.random.choice(np.arange(1, 62), size = n_players, replace = False) # Maybe replace by model that gets AGE and RAPM to deduce draft_num
        else:
            draft_pick_number = np.zeros_like(zero_array)
        is_rookie = np.ones_like(ratings)
    elif type == "undrafted":
        ages = age_undrafted_samp.sample(n_players) if n_players > 0 else np.zeros(0)
        ratings, mu, belief = talent_model.sample_undrafted(ages, np.random)
        draft_pick_number = np.full(n_players, 61.0)
        is_rookie = np.ones_like(ratings)
    else:
        raise Exception("DID NOT SELECT THE CORRECT TYPE FOR SAMPLING. USE 'vets', 'rookies' or 'undrafted'")
    m, mm, v, vm, cv = belief
    rows = np.zeros((n_players, N_PLAYER_COLS))
    for col, val in [(RATING, ratings), (AGE, ages), (DRAFT_PICK_NUMBER, draft_pick_number), (IS_ROOKIE, is_rookie),
                     (BELIEF, m), (BELIEF_VAR, v), (MU, mu), (BELIEF_MU, mm), (BELIEF_MU_VAR, vm), (BELIEF_COV, cv)]:
        rows[:, col] = val            # TEAM, CONTRACT_LEN, SALARY, OFFERS, BIRD_TEAM, SEASON_POSS start at 0
    return rows

def agent_to_team_id(agent: str, adjustment: bool = True) -> int:
    """The value stored in players[:, TEAM] for this agent's roster.
    1-indexed; 0 (FREE_AGENT_MARKER) means unsigned."""
    if adjustment:
        return int(agent.split("_")[1]) + 1
    else:
        return int(agent.split("_")[1])


def pick_initial_players(config):
    n_per_team = config.initial_players_per_team
    n_to_pick = n_per_team * config.n_teams

    idx = np.arange(1, config.n_players + 1)
    alpha = 0.3
    score = idx ** (-alpha)
    p = score / score.sum()

    players_to_assign = np.random.choice(range(config.n_players), size = n_to_pick, replace = False, p = p)

    return sorted(players_to_assign), n_per_team


def initial_endowment(state, config):
    players_to_assign, n_per_team = pick_initial_players(config)
    picked_players = state.players[players_to_assign]
    n_picked_players = len(picked_players)

    # How many players go to each team
    while True:
        repeated = np.repeat(np.arange(1, config.n_teams + 1), n_per_team)
        counts = np.random.multinomial(n_picked_players, 
                                np.ones(config.n_teams) / config.n_teams)

        # print(counts)
        if np.all(counts <= config.players_per_team): 
            break

    team_ids = np.repeat(np.arange(1, config.n_teams + 1), counts)
    np.random.shuffle(team_ids)

    # Assigning players to teams
    state.players[players_to_assign, TEAM] = team_ids

    # --- Contract length + salary from the fitted forests ---
    rating = picked_players[:, RATING]
    is_rookie = picked_players[:, IS_ROOKIE]

    # Year of the contract each player is currently in (rookies are in year 1)
    year_of_contract = sample_pmf(orig_contr_obj, n_picked_players)
    year_of_contract = np.where(is_rookie == 1, 1, year_of_contract)

    common = dict(rating=rating,
                  age=picked_players[:, AGE],
                  draft_number=picked_players[:, DRAFT_PICK_NUMBER],
                  is_rookie=is_rookie,
                  year_of_contract=year_of_contract,
                  season=SIM_SEASON)

    c_lengths = contract_sampler.sample(**common)
    c_lengths = np.clip(c_lengths, min(config.contract_lengths), max(config.contract_lengths))
    state.players[players_to_assign, CONTRACT_LEN] = c_lengths

    # Salary is conditioned on the contract length we just drew
    salary_sim = salary_sampler.sample(collapse_years=c_lengths, **common)
    ranges = np.asarray(config.salary_ranges, dtype=float)
    salaries = ranges[np.abs(ranges[None, :] - salary_sim[:, None]).argmin(axis=1)]  # snap to the sim's grid
    state.players[players_to_assign, SALARY] = salaries