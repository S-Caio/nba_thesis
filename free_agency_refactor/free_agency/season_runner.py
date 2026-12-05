"""
Orchestrates one season. Split into stages so each piece can be tested and
reasoned about independently:

  1. run_game_simulation   -- thin wrapper around season_sim.play_season
  2. update_win_records    -- mutates state.team_win_pct / team_has_history
  3. build_standings       -- PURE: wins -> ranked standings + rewards +
                               draft order. No printing, no state mutation,
                               no randomness (the lottery draw itself lives
                               in season_sim.draft_lottery and is passed in
                               as order_dict). This is the function you
                               actually want unit tests on.
  4. print_standings       -- all I/O, isolated so it never needs testing
  5. simulate_and_reward_season -- thin orchestrator, same public signature
                                    as before so env.py doesn't change.

`reward_func` is your existing reward-shaping function; plug it in from
wherever you already keep it.
"""
from dataclasses import dataclass

import numpy as np

from .constants import LeagueConfig
from .state import LeagueState
from .season_sim import play_season, draft_lottery, seed_position
from .utils import reward_func, luxury_tax  # your existing reward-shaping function
from .parameters import ParameterHolder

PLAYOFF_CUTOFF = 16  # positions 1-16 make the playoffs; matches the original


@dataclass
class StandingEntry:
    agent_name: str
    position: int          # 1 = best record
    wins: int
    reward: float
    draft_position: int    # 1 = first pick next season
    made_playoffs: bool


def effective_lineup(lineup, filled):
    """Lineup weights over the filled roster slots only.
    HEURISTIC: an empty roster slot's minutes go to the players on the roster, in proportion to their
    slot's weight (the lineup is renormalized over filled slots), instead of an empty slot playing as a
    rating-0 player."""
    w = np.where(filled, lineup, 0.0)
    total = w.sum()
    return w / total if total > 0 else w


def calc_adj_team_ratings(state, config, lineup_dict):
    adj_team_ratings = {}
    for agent_id in range(config.n_teams):
        agent = f"team_{agent_id}"
        weights = effective_lineup(lineup_dict[agent], state.team_player_ids[agent] >= 0)
        adj_team_ratings[agent] = state.teams[agent].dot(weights)

    return adj_team_ratings

# --- 1. Game simulation ---------------------------------------------------

def run_game_simulation(state: LeagueState, config: LeagueConfig, parameters: ParameterHolder, game_list, pct_to_play, wins = None, games_played = None):
    """Compute each team's aggregate rating and simulate the season."""
    # team_ratings = [state.teams[f"team_{i}"].dot(state.team_lineups[f"team_{i}"]) for i in range(config.n_teams)]
    state.team_adj_rating = calc_adj_team_ratings(state, config, state.team_lineups)
    team_ratings = list(state.team_adj_rating.values())
    return play_season(team_ratings, game_list, pct_to_play=pct_to_play,
                       wins = wins, games_played=games_played)


# --- 2. Win record bookkeeping --------------------------------------------

def update_win_records(state: LeagueState, wins, games_played) -> None:
    """Mutates state.team_win_pct / team_has_history from raw wins/games_played."""
    for team_idx, total_wins in enumerate(wins):
        agent_name = f"team_{team_idx}"
        team_games = games_played[team_idx]
        state.team_win_pct[agent_name] = total_wins / team_games if team_games > 0 else 0.0
        state.team_has_history[agent_name] = 1.0



def get_standings_simple(win_pct_dict):
    """Rank 1 = best win pct. Ties are broken at random, so no team index is favoured."""
    teams = list(win_pct_dict.keys())
    pcts = np.array([win_pct_dict[t] for t in teams])
    order = np.lexsort((np.random.random(len(teams)), -pcts))
    return {teams[i]: rank for rank, i in enumerate(order, start=1)}


# --- 3. Standings / rewards / draft order (pure, testable) ---------------

def build_standings(wins, order_dict: dict[int, int], parameters: ParameterHolder, state: LeagueState, config: LeagueConfig) -> tuple[list[StandingEntry], dict[str, int]]:
    """
    Pure function: given each team's win total and a lottery result
    (seed -> pick number), returns the full ranked standings with rewards
    and next season's draft position already computed. Deterministic
    given its inputs, except that ties in wins are broken at random.
    """
    # Most wins first; ties broken at random, so no team index is favoured
    order = np.lexsort((np.random.random(len(wins)), -np.asarray(wins)))
    ranked_teams = [(int(i), wins[i]) for i in order]
    standings = []
    standings_dict = {}

    for position, (team_idx, total_wins) in enumerate(ranked_teams, start=1):
        win_pct = total_wins / 82
        # print(f"Team {team_idx} with win total {total_wins} and position {position} had a win percentage of {win_pct}")
        agent_name = f"team_{team_idx}"
        made_playoffs = position <= PLAYOFF_CUTOFF
        salary = state.team_salaries[agent_name]
        # print(f"TEAM SALARY for team {agent_name} and idx{team_idx} IS {salary}")
        

        reward_val = reward_func(win_pct, made_playoffs, playoff_bonus = parameters.playoff_bonus, kappa = parameters.kappa_wins)
        tax_val = luxury_tax(salary, config.luxury_tax_threshold, parameters)
        if made_playoffs:
            # reward_val += parameters.playoff_bonus # Already handled in reward_func
            draft_position = 31 - position
        else:
            draft_seed = seed_position(position)
            draft_position = order_dict[draft_seed]
            # reward_val = reward_func(draft_position, k=0.4)


        entry = StandingEntry(
            agent_name=agent_name,
            position=position,
            wins=int(total_wins),
            reward= reward_val - tax_val,
            draft_position=draft_position,
            made_playoffs=made_playoffs,
        )

        standings.append(entry)

        standings_dict[agent_name] = int(position)

    return standings, standings_dict


def apply_standings(standings: list[StandingEntry], rewards: dict[str, float]) -> list[str]:
    """Mutates `rewards` in place (matching env's self.rewards contract)
    and returns the full_draft_order derived from the standings."""
    full_draft_order = [None] * len(standings)
    for entry in standings:
        rewards[entry.agent_name] = entry.reward
        full_draft_order[entry.draft_position - 1] = entry.agent_name
    return full_draft_order


# --- 4. Printing (all I/O, isolated) --------------------------------------

def print_standings(standings: list[StandingEntry], agent_name_mapping: dict[str, str]) -> None:
    print("\n" + "=" * 55)
    print(f"{'RANK':<6} | {'TEAM NAME':<25} | {'WINS':<5} | {'REWARD':<8}")
    print("=" * 55)

    for entry in standings:
        real_name = agent_name_mapping[entry.agent_name]
        playoff_marker = "⭐" if entry.made_playoffs else "  "
        print(f"{entry.position:<2} {playoff_marker} | {real_name:<25} | "
              f"{entry.wins:<5} | {entry.reward:.4f}")
        if entry.position == PLAYOFF_CUTOFF:
            print("-" * 55)

    print("=" * 55 + "\n")


# --- 5. Orchestrator -------------------------------------------------------

def simulate_and_reward_season(state: LeagueState, config: LeagueConfig,
                                game_list, agent_name_mapping: dict[str, str],
                                rewards: dict[str, float], lottery_type: str = "old") -> tuple[tuple[str], dict[str, int]]:
    """Same public signature as before -- env.py doesn't need to change."""
    wins, games_played = run_game_simulation(state, config, game_list)
    update_win_records(state, wins, games_played)

    _, order_dict = draft_lottery(type = lottery_type)
    standings, standings_dict = build_standings(wins, order_dict)

    # print_standings(standings, agent_name_mapping)
    return apply_standings(standings, rewards), standings_dict


def apply_standings_parallel(standings: list[StandingEntry], rewards: dict[str, float]) -> list[str]:
    """Mutates `rewards` in place (matching env's self.rewards contract)
    and returns the full_draft_order derived from the standings."""
    full_draft_order = [None] * len(standings)
    for entry in standings:
        rewards[entry.agent_name] = entry.reward
        full_draft_order[entry.draft_position - 1] = entry.agent_name
    return full_draft_order, rewards


def simulate_and_reward_season_parallel(state: LeagueState, config: LeagueConfig,
                                game_list, agent_name_mapping: dict[str, str],
                                rewards: dict[str, float]) -> tuple[tuple[str], dict[str, int]]:
    """Same public signature as before -- env.py doesn't need to change."""
    wins, games_played = run_game_simulation(state, config, game_list)
    update_win_records(state, wins, games_played)

    _, order_dict = draft_lottery()
    standings, standings_dict = build_standings(wins, order_dict)
    full_draft_order, rewards = apply_standings_parallel(standings, rewards)

    # print_standings(standings, agent_name_mapping)
    return full_draft_order, rewards, standings_dict


def get_and_apply_rewards(wins, rewards, parameters, state: LeagueState, config: LeagueConfig):
    _, order_dict = draft_lottery()
    standings, standings_dict = build_standings(wins, order_dict, parameters, state=state, config=config)
    full_draft_order, rewards = apply_standings_parallel(standings, rewards)
    return full_draft_order, rewards, standings_dict