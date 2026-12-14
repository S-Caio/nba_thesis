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

from .constants import (LeagueConfig, RATING, TEAM, AGE, DRAFT_PICK_NUMBER, IS_ROOKIE, CONTRACT_LEN, SALARY,
                        BELIEF, BELIEF_VAR, SEASON_POSS, POSS_PER_TEAM_GAME, MU, BELIEF_COLS, BIRD_TEAM, RFA_ELIGIBLE)
from .state import LeagueState, _generate_players, assign_uids, RATING_LOC, RATING_SHAPE, POTENTIAL_SHAPE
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
    belief, rapm = talent_model.measure_and_update(p[played, RATING], *p[played][:, BELIEF_COLS].T,
                                                   p[played, SEASON_POSS], np.random)
    p[np.ix_(played, BELIEF_COLS)] = np.column_stack(belief)
    state.season_rapm = np.full(len(p), np.nan)   # diagnostics only, never observed (see LeagueState)
    state.season_rapm[played] = rapm


def player_update(state: LeagueState) -> None:
    """Season -> next season, for every player (after observe_season and pick_retirees):
      1. the rookie flag is cleared for players who played;
      2. age + 1;
      3. true talent evolves (state-space transition, at the new age, toward the player's permanent level MU);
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
    p[:, RATING] = talent_model.evolve(p[:, RATING], p[:, MU], age_new, np.random)
    p[:, BELIEF_COLS] = np.column_stack(talent_model.predict_belief(*p[:, BELIEF_COLS].T, age_new))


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

def draft_value(thetas: np.ndarray, mus: np.ndarray, ages: np.ndarray, horizon: int) -> np.ndarray:
    """Draft board: expected sum of TRUE talent over the rookie's first `horizon` seasons (this one included), given
    his true theta, permanent level mu and age. The talent model is linear-Gaussian, so the expected path is
    talent_model.mean_step applied without the shock. The draft takes the highest value first.
    HEURISTIC (user decision, 2026-12-12): perfect information, i.e. no scouting noise, and the scout sees the
    rookie's transitory form (theta - mu) too. In the data, draft position is driven strongly by age (Spearman
    +0.54, younger earlier) and only weakly by talent, so this draft is far more informative than the real one.
    Exits are ignored (first-round picks stay ~3.9 of their first 4 seasons in the eval rollout).
    Replaced rank(mu) + rank(youth) (2026-12-11), which ranked worst of the rules tested offline on every target
    (sum / peak of realised theta over 4 and 10 seasons): it ignored the rookie's current theta, and adding ranks
    gave the narrow age spread (SD 1.6 years) the same weight as talent."""
    theta = np.asarray(thetas, dtype=float)
    ages = np.asarray(ages, dtype=float)
    total = theta.copy()
    for k in range(1, horizon):
        theta = talent_model.mean_step(theta, mus, ages + k)
        total += theta
    return total

def pick_retirees(state: LeagueState) -> np.ndarray:
    """Rows of the players who exit: each player independently with probability = his exit risk (2026-12-11; the
    number of exits varies by season). Must be called on the state of the season just played, BEFORE
    player_update / contract_update: the exit model predicts "season t was the last" from age, talent, contract
    years left and rookie status AT t."""
    return np.flatnonzero(np.random.random(len(state.players)) < exit_risk(state.players))

def churn_player_pool(state: LeagueState, config: LeagueConfig, retire_idx: np.ndarray) -> np.ndarray:
    """Replace the exits (rows `retire_idx`, from pick_retirees) with new players, keeping the league at exactly
    n_players. Called after contract_update, so expired contracts are already free agents.

    Elastic replacement pool (2026-12-11):
      - every season n_new_entrants_per_season (60) players are drafted;
      - more exits than that: the extra rows get UNDRAFTED replacement players (state_space_re.py's undrafted
        prior), who enter as ordinary free agents;
      - fewer exits: the draftees also replace the lowest-belief free agents, who leave the league.
    Returns the rows of the draftees (for assign_rookie_draft). Rows are overwritten in place."""
    n_draft = config.n_new_entrants_per_season
    rows = np.asarray(retire_idx, dtype=np.int64)
    if len(rows) < n_draft:
        fa = np.setdiff1d(np.flatnonzero(state.players[:, TEAM] == 0), rows)
        n_extra = n_draft - len(rows)
        assert len(fa) >= n_extra, "not enough free agents to make room for the draft"
        worst = fa[np.argsort(state.players[fa, BELIEF], kind="stable")[:n_extra]]
        rows = np.r_[rows, worst]
    draft_rows, undrafted_rows = rows[:n_draft], rows[n_draft:]
    state.players[draft_rows] = new_entrants(n_draft, type="rookie")
    state.players[undrafted_rows] = _generate_players(len(undrafted_rows), type="undrafted")
    state.draft_rights[rows] = 0   # the rows now hold new people
    assign_uids(state, rows)        # new people: fresh ids, no RFA flag
    state.turnover_log = {"exits": len(retire_idx), "undrafted": len(undrafted_rows),
                          "forced_out": max(0, n_draft - len(retire_idx))}
    return draft_rows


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
    state.players[player_idx, RFA_ELIGIBLE] = 0.0     # a cut player is no longer on his rookie deal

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

    # Draft board: expected sum of true talent over the first config.draft_horizon seasons (draft_value)
    rookie_value = draft_value(state.players[rookie_idx, RATING], state.players[rookie_idx, MU],
                               state.players[rookie_idx, AGE], config.draft_horizon)
    sorted_rookie_idx = rookie_idx[np.argsort(-rookie_value, kind="stable")]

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
            state.players[player_idx, RFA_ELIGIBLE] = 1.0   # first-round rookie deal: restricted free agent when it expires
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
    rookie_idx = churn_player_pool(state, config, retire_idx)
    fortfeited_picks = assign_rookie_draft(state, config, full_draft_order, rookie_idx)
    return fortfeited_picks