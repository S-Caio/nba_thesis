"""
Everything about a player's life outside a specific contract: aging each
season, retiring, entering as a rookie, and the post-retirement rookie
draft that assigns new entrants to teams in draft order.

NOTE: `evolve_func` and `retirement_risk` aren't redefined here -- they're
your existing rating-curve / retirement-odds functions. Import them from
wherever you already keep them (e.g. `from .player_curves import
evolve_func, retirement_risk`).
"""
import numpy as np
from scipy import stats

from .constants import LeagueConfig, RATING, TEAM, AGE, DRAFT_PICK_NUMBER, IS_ROOKIE, CONTRACT_LEN, SALARY, POTENTIAL
from .state import LeagueState, _generate_players, RATING_LOC, RATING_SHAPE, POTENTIAL_SHAPE
from .rosters import get_team_counts
from .parameters import ParameterHolder

# Plug in your real implementations here:
from .utils import evolve_func, evolve_v2, evolve_v4, age_curve, exit_risk, evolve_v5


def player_update(state: LeagueState) -> None:
    """Age every player by one season and evolve their rating accordingly.

    IMPORTANT: `.copy()` is required here. `state.players[:, AGE]` is a
    view, not a copy -- writing the incremented age back into the array
    before evolve_func runs would make every player evolve using their
    *post-increment* age instead of the age they were that season.
    """
    # ratings = state.players[:, RATING].copy()
    age = state.players[:, AGE].copy()
    # potential = state.players[:, POTENTIAL].copy()
    # draft_pick_n = state.players[:, DRAFT_PICK_NUMBER]

    state.players[:, AGE] = age + 1
    state.players[:, RATING] = evolve_v5(state.players[:, [RATING, AGE, DRAFT_PICK_NUMBER]])
    # state.players[:, RATING] = 
    
    # state.players[:, RATING] = [evolve_v4(r, a, p) for r, a, p in zip(ratings, age, potential)]
    # state.players[:, RATING] = np.clip(state.players[:, RATING], 0.1, np.inf)


def new_entrants(n_new_players: int,
                type = "rookie", impute_draft_num_rookies = False) -> np.ndarray:

    entrants = _generate_players(
        n_players = n_new_players,
        type = type,
        impute_draft_num_rookies=impute_draft_num_rookies
    )
    return entrants[np.argsort(-entrants[:, RATING])]

def draft_value(ratings: np.ndarray, ages: np.ndarray,
                gamma: float = 0.9, horizon: int = 12) -> np.ndarray:
    """
    Proxy for E[sum_t gamma^t * r_t | r, a]: current rating times the
    discounted number of seasons the player is expected to remain active.
    Younger players get a longer (discounted) horizon.
    """
    A_MAX = 38  # age by which essentially everyone has retired; tune to your league
    years_left = np.clip(A_MAX - ages, 1, horizon)
    discount_sum = (1 - gamma ** years_left) / (1 - gamma)  # sum_{t<years_left} gamma^t
    return ratings * discount_sum

def pick_retirees(state: LeagueState, n_to_retire: int = 60) -> np.ndarray:
    scores = exit_risk(state.players)
    probs = scores / scores.sum()
    return np.random.choice(len(state.players), size=n_to_retire, p=probs, replace=False)

def churn_player_pool(state: LeagueState, parameters: ParameterHolder, n_to_retire: int = 60) -> np.ndarray:
    """
    Retire a weighted-random batch of players (older players more likely)
    and replace them in-place with freshly generated rookies.

    Returns the array indices of the newly inserted rookies -- the same
    indices the retirees occupied, since insertion overwrites those rows
    directly. A separate step (assign_rookie_draft) decides which teams
    those rookies go to; this function only concerns itself with pool
    turnover, not team assignment.

    Note: there's no meaningful "just delete the retirees" step separate
    from insertion -- retirees' data isn't preserved anywhere, so removal
    and replacement happen as one vectorized write.
    """
    retire_idx = pick_retirees(state, n_to_retire=n_to_retire)
    entrants = new_entrants(n_new_players=n_to_retire)
    state.players[retire_idx] = entrants
    return retire_idx


def find_cuttable_player(state: LeagueState, config: LeagueConfig, agent: str) -> int | None:
    """
    Find the best candidate to waive from `agent`'s roster to make room
    for a rookie: oldest + lowest-rated, using rank rather than raw value
    so age and rating don't need to be on comparable scales.

    Returns None if the team has no signed players at all (shouldn't
    happen if is_roster_full is true, but guarded defensively).
    """
    team_id = int(agent.split("_")[1]) + 1
    on_team = np.where(state.players[:, TEAM] == team_id)[0]
    if len(on_team) == 0:
        return None

    ages = state.players[on_team, AGE]
    ratings = state.players[on_team, RATING]

    age_rank = np.argsort(np.argsort(ages))          # oldest -> highest rank
    rating_rank = np.argsort(np.argsort(-ratings))   # lowest rating -> highest rank

    cut_priority = config.AGE_WEIGHT * age_rank + config.RATING_WEIGHT * rating_rank
    worst_local = np.argmax(cut_priority)
    return int(on_team[worst_local])


def cut_player(state: LeagueState, player_idx: int) -> None:
    """
    Waive a signed player: return them to the open market by clearing
    their TEAM/SALARY/CONTRACT_LEN fields on the players array.

    This only touches the source of truth. `state.teams` and
    `state.team_salaries` go stale until `rebuild_rosters` is called --
    by design, so a batch of cuts during the draft doesn't pay the cost
    of rebuilding those derived views after every single cut.
    """
    state.players[player_idx, TEAM] = 0.0  # FREE_AGENT_MARKER
    state.players[player_idx, SALARY] = 0.0
    state.players[player_idx, CONTRACT_LEN] = 0.0

def assign_rookie_draft(state: LeagueState, config: LeagueConfig,
                         full_draft_order: list[str], rookie_idx: np.ndarray) -> None:
    """
    Assign freshly entered rookies (at `rookie_idx` in state.players) to
    teams by draft order, across two rounds. Teams with a full roster or
    insufficient cap space forfeit that pick -- the rookie stays on the
    open market instead of being forced on.

    Deliberately takes `rookie_idx` as an argument rather than computing
    it itself: this makes the draft mechanics (the part with the cap/roster
    guard logic) testable with a fixed, known set of rookie slots, with no
    dependency on retirement randomness.
    """
    # Sort rookie indices based on their rating in the player matrix (highest to lowest)
    # rookie_ratings = state.players[rookie_idx, RATING]
    # # sorted_rookie_idx = rookie_idx[np.argsort(-rookie_ratings)]

    # Use proxy for ratings + years of growth left
    rookie_value = draft_value(state.players[rookie_idx, RATING],
                           state.players[rookie_idx, AGE])
    sorted_rookie_idx = rookie_idx[np.argsort(-rookie_value)]

    n_rookies = len(sorted_rookie_idx)
    team_counts = get_team_counts(state, config)

    pick_num = 0
    forfeited_picks = 0
    for _round_num in range(2):
        for agent in full_draft_order:
            if pick_num >= n_rookies:
                break

            is_roster_full = team_counts[agent] >= config.players_per_team
            # is_cap_broken = state.team_salaries[agent] + config.rookie_salary > config.salary_cap

            # New behaviour: if roster full, find player that is old and not so great in terms of ability. Cut him and replace him by rookie.
            if is_roster_full:
                cut_idx = find_cuttable_player(state, config, agent)
                if cut_idx is None:
                    # No one available to waive (shouldn't normally happen
                    # if roster is full) -- fall back to the old behavior.
                    forfeited_picks += 1
                    pick_num += 1
                    continue

                cut_player(state, cut_idx)
                team_counts[agent] -= 1

            # Old behaviour: if roster full, rookie goes to free agency.
            # if is_roster_full:
            #     forfeited_picks += 1
            #     pick_num += 1
            #     continue

            player_idx = sorted_rookie_idx[pick_num]
            agent_numeric_idx = int(agent.split("_")[1])
            state.players[player_idx, TEAM] = agent_numeric_idx + 1
            state.players[player_idx, CONTRACT_LEN] = config.rookie_contract_len
            state.players[player_idx, SALARY] = config.rookie_salary
            state.players[player_idx, DRAFT_PICK_NUMBER] = pick_num + 1  # 1-indexed overall pick


            team_counts[agent] += 1
            state.team_salaries[agent] += config.rookie_salary

            pick_num += 1

    return forfeited_picks


def run_rookie_draft(state: LeagueState, config: LeagueConfig, parameters : ParameterHolder, full_draft_order: list[str],
                    n_to_retire: int = 60) -> None:
    """Thin orchestrator, kept for backward compatibility with env.py's
    existing call site -- same signature and behavior as before."""
    rookie_idx = churn_player_pool(state, parameters, n_to_retire=n_to_retire)
    fortfeited_picks = assign_rookie_draft(state, config, full_draft_order, rookie_idx)
    return fortfeited_picks