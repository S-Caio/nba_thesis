"""
Roster bookkeeping. These functions derive `teams` / `team_salaries` from
the source of truth (the TEAM column in `players`), and report on current
occupancy. Nothing here decides *who* gets signed -- that's contracts.py.
"""
import numpy as np

from .constants import LeagueConfig, RATING, TEAM, SALARY, BELIEF
from .state import LeagueState


def roster_size(state: LeagueState, agent: str) -> int:
    """Number of players signed by `agent`. Occupancy always comes from the TEAM column
    of `players` (team ids are 1-indexed), never from rating values: ratings can be 0 or negative."""
    return int(np.count_nonzero(state.players[:, TEAM] == int(agent.split("_")[1]) + 1))


def get_team_counts(state: LeagueState, config: LeagueConfig) -> dict[str, int]:
    counts = {f"team_{i}": 0 for i in range(config.n_teams)}
    owned_mask = state.players[:, TEAM] > 0
    for marker in state.players[owned_mask, TEAM].astype(int):
        counts[f"team_{marker - 1}"] += 1
    return counts


def rebuild_rosters(state: LeagueState, config: LeagueConfig) -> None:
    """Recompute the roster views and `team_salaries` from scratch based on each
    player's TEAM ownership marker. Call this after any bulk player-array
    mutation (aging, retirement, rookie draft) to keep views in sync.

    Each team's players are ordered by BELIEF (best first): coaches hand out minutes
    (the lineup weights, applied by slot) by how good they believe players are. Three
    views share that slot order: `teams` (true talent, used to play games),
    `teams_belief` (what agents observe) and `team_player_ids` (rows in `players`)."""
    n = config.players_per_team
    for agent in state.teams:
        rows = np.flatnonzero(state.players[:, TEAM] == int(agent.split("_")[1]) + 1)[:n]
        rows = rows[np.argsort(-state.players[rows, BELIEF], kind="stable")]
        k = len(rows)
        state.teams[agent] = np.zeros(n)
        state.teams[agent][:k] = state.players[rows, RATING]
        state.teams_belief[agent] = np.zeros(n)
        state.teams_belief[agent][:k] = state.players[rows, BELIEF]
        state.team_player_ids[agent] = -np.ones(n, dtype=np.int64)
        state.team_player_ids[agent][:k] = rows
        state.team_salaries[agent] = float(state.players[rows, SALARY].sum())


def print_team_rosters(state: LeagueState, config: LeagueConfig,
                        agent_name_mapping: dict[str, str]) -> None:
    print("\n" + "═" * 75)
    print(f"{'TEAM NAME':<25} | {'ROSTER RATINGS (Top 10 Slots)':<35} | {'TOTAL STRENGTH':<12}")
    print("═" * 75)

    for agent, team_vector in state.teams.items():
        real_name = agent_name_mapping[agent]
        active_players = team_vector[:roster_size(state, agent)]   # filled slots come first
        total_strength = np.sum(team_vector)

        if len(active_players) > 0:
            ratings_str = ", ".join(f"{r:.2f}" for r in active_players)
            if len(ratings_str) > 33:
                ratings_str = ratings_str[:30] + "..."
            roster_display = f"[{ratings_str}] ({len(active_players)}/{config.players_per_team})"
        else:
            roster_display = f"Empty (0/{config.players_per_team})"

        print(f"{real_name:<25} | {roster_display:<35} | {total_strength:<12.2f}")

    print("═" * 75 + "\n")
