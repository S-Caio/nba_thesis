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

from .constants import (LeagueConfig, RATING, TEAM, AGE, DRAFT_PICK_NUMBER, IS_ROOKIE, CONTRACT_LEN, SALARY,
                        BELIEF, BELIEF_VAR, SEASON_POSS, POSS_PER_TEAM_GAME)
from .state import LeagueState, _generate_players, RATING_LOC, RATING_SHAPE, POTENTIAL_SHAPE
from .rosters import get_team_counts
from .parameters import ParameterHolder
from .season_runner import effective_lineup

# Plug in your real implementations here:
from .utils import exit_risk
from .useful_objects import talent_model


def observe_season(state: LeagueState) -> None:
    """End of season: the league observes this season's RAPM (simulated from true talent and the possessions
    played) and updates its belief (Kalman update). Players with no possessions (e.g. free agents) skip this.
    Afterwards BELIEF is the FILTERED talent of the season just played, the quantity the exit model was fit on,
    so this runs before pick_retirees; player_update (aging etc.) runs after it."""
    p = state.players
    played = p[:, SEASON_POSS] > 0
    p[played, BELIEF], p[played, BELIEF_VAR], _ = talent_model.measure_and_update(
        p[played, RATING], p[played, BELIEF], p[played, BELIEF_VAR], p[played, SEASON_POSS], np.random)


def player_update(state: LeagueState) -> None:
    """Season -> next season, for every player (after observe_season and pick_retirees):
      1. the rookie flag is cleared for players who played;
      2. age + 1;
      3. true talent evolves (state-space transition, at the new age);
      4. the belief is carried into the new season (Kalman prediction).

    IMPORTANT: `.copy()` is required for the ages: `state.players[:, AGE]` is a view.
    """
    p = state.players
    played = p[:, SEASON_POSS] > 0
    p[:, SEASON_POSS] = 0.0
    # In the data, is_rookie = "no NBA history at all": a player stops being a rookie once he has played.
    p[played, IS_ROOKIE] = 0.0

    age_new = p[:, AGE].copy() + 1
    p[:, AGE] = age_new
    p[:, RATING] = talent_model.evolve(p[:, RATING], age_new, np.random)
    p[:, BELIEF], p[:, BELIEF_VAR] = talent_model.predict_belief(p[:, BELIEF], p[:, BELIEF_VAR], age_new)


def accumulate_possessions(state: LeagueState, games_in_chunk: np.ndarray) -> None:
    """Credit each rostered player with the possessions he played in the last chunk of games:
    5 players on court x his slot's lineup weight (share of the 240 minutes) x games x possessions per game.
    Empty slots' minutes are handed to the rostered players (season_runner.effective_lineup)."""
    for team_idx, agent in enumerate(state.teams):
        ids = state.team_player_ids[agent]
        on = ids >= 0
        weights = effective_lineup(state.team_lineups[agent], on)[on]
        state.players[ids[on], SEASON_POSS] += 5 * weights * games_in_chunk[team_idx] * POSS_PER_TEAM_GAME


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
    sum_{h<horizon} gamma^h E[theta_{t+h} | theta_t, age]: the player's expected true-talent path under the
    fitted state-space transition (c + rho*theta + age drift), discounted. Additive in theta, so the age
    (growth) effect has the right sign for negative ratings too.
    HEURISTIC: gamma and horizon are not estimated; retirement risk is ignored.
    """
    m = np.asarray(ratings, dtype=float)
    ages = np.asarray(ages, dtype=float)
    value = m.copy()
    for h in range(1, horizon):
        m, _ = talent_model.predict_belief(m, np.zeros_like(m), ages + h)   # mean step = E[theta' | theta]
        value += gamma ** h * m
    return value

def pick_retirees(state: LeagueState, n_to_retire: int = 60) -> np.ndarray:
    """Rows of the players who exit, drawn without replacement with weights proportional to exit risk.

    Must be called on the state of the season just played, BEFORE player_update / contract_update: the exit
    model predicts "season t was the last" from age, talent, contract years left and rookie status AT t.

    HEURISTIC: players unsigned for the whole season have collapse_years = 0, outside the training data (1-5);
    the model's extrapolation (mean risk ~0.55) is used as is.
    APPROXIMATION: exactly n_to_retire players exit (risk used as sampling weight, not as a probability)."""
    scores = exit_risk(state.players)
    probs = scores / scores.sum()
    return np.random.choice(len(state.players), size=n_to_retire, p=probs, replace=False)

def churn_player_pool(state: LeagueState, retire_idx: np.ndarray) -> np.ndarray:
    """
    Replace the retirees (rows `retire_idx`, from pick_retirees) in-place with freshly generated rookies.

    Returns the array indices of the newly inserted rookies -- the same
    indices the retirees occupied, since insertion overwrites those rows
    directly. A separate step (assign_rookie_draft) decides which teams
    those rookies go to; this function only concerns itself with pool
    turnover, not team assignment.

    Note: there's no meaningful "just delete the retirees" step separate
    from insertion -- retirees' data isn't preserved anywhere, so removal
    and replacement happen as one vectorized write.
    """
    entrants = new_entrants(n_new_players=len(retire_idx))
    state.players[retire_idx] = entrants
    state.draft_rights[retire_idx] = 0   # the rows now hold new people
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
    teams by draft order, across two rounds.

    Round 1: the pick gets a guaranteed rookie contract and a roster spot; a team with a full roster cuts a
    player (find_cuttable_player) to make room.
    Round 2: the pick gets no contract and no roster spot. He stays in the free-agent pool and the drafting team
    holds exclusive rights to sign him during this offseason's free agency (state.draft_rights; cleared when
    free agency ends, contracts.update_bird_at_the_end_of_free_agency). Guaranteeing all 60 picks filled
    nearly every slot freed by expiring contracts before free agency opened.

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
    for round_num in range(2):
        for agent in full_draft_order:
            if pick_num >= n_rookies:
                break

            if round_num == 1:   # second round: exclusive signing rights, no contract
                player_idx = sorted_rookie_idx[pick_num]
                state.players[player_idx, DRAFT_PICK_NUMBER] = pick_num + 1
                state.draft_rights[player_idx] = int(agent.split("_")[1]) + 1
                pick_num += 1
                continue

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
                    retire_idx: np.ndarray) -> int:
    """Replace the retirees (picked by pick_retirees on the season just played) with new entrants and draft
    them. Returns the number of forfeited picks."""
    rookie_idx = churn_player_pool(state, retire_idx)
    fortfeited_picks = assign_rookie_draft(state, config, full_draft_order, rookie_idx)
    return fortfeited_picks