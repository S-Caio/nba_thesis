"""
Tests for contracts.py. These build a small, fully-controlled LeagueState
by hand rather than going through the env, so each guard clause can be
tested in isolation with no randomness involved.
"""
import numpy as np
import pytest

from free_agency.constants import LeagueConfig, RATING, TEAM, AGE, CONTRACT_LEN, SALARY
from free_agency.state import LeagueState
from free_agency.contracts import handle_signing, contract_update


def make_state(n_players=4, players_per_team=2, agents=("team_0", "team_1")):
    """Minimal deterministic league: 4 players, ratings 4,3,2,1, all free agents."""
    players = np.array([
        [4.0, 0, 25, 0, 0],
        [3.0, 0, 26, 0, 0],
        [2.0, 0, 27, 0, 0],
        [1.0, 0, 28, 0, 0],
    ])[:n_players]
    teams = {a: np.zeros(players_per_team) for a in agents}
    team_salaries = {a: 0.0 for a in agents}
    team_win_pct = {a: 0.5 for a in agents}
    team_has_history = {a: 0.0 for a in agents}
    return LeagueState(players, teams, team_salaries, team_win_pct, team_has_history)


def make_config():
    return LeagueConfig(salary_cap=20.0,
                         salary_ranges=np.array([0, 5, 10, 15]),
                         contract_lengths=np.array([1, 2, 3]))


# --- handle_signing ------------------------------------------------------

def test_successful_signing_updates_player_team_and_roster():
    state = make_state()
    config = make_config()

    # player_id=0, salary_idx=1 (5), contract_len_idx=0 (1 year)
    handle_signing(state, config, "team_0", (0, 1, 0))

    assert state.players[0, TEAM] == 1  # team_0 -> numeric idx 0 -> marker 1
    assert state.players[0, SALARY] == 5
    assert state.players[0, CONTRACT_LEN] == 1
    assert state.team_salaries["team_0"] == 5
    assert state.teams["team_0"][0] == 4.0  # rating landed in first empty slot


def test_signing_already_owned_player_is_a_no_op():
    state = make_state()
    config = make_config()
    state.players[0, TEAM] = 2  # already on team_1

    handle_signing(state, config, "team_0", (0, 1, 0))

    assert state.team_salaries["team_0"] == 0
    assert state.teams["team_0"][0] == 0.0


def test_signing_that_would_break_cap_is_a_no_op():
    state = make_state()
    config = make_config()
    state.team_salaries["team_0"] = 18.0  # cap is 20

    handle_signing(state, config, "team_0", (0, 1, 0))  # offers 5 -> would total 23

    assert state.players[0, TEAM] == 0  # still a free agent
    assert state.team_salaries["team_0"] == 18.0  # unchanged


def test_signing_onto_full_roster_is_a_no_op():
    state = make_state(players_per_team=2)
    config = make_config()
    state.teams["team_0"] = np.array([9.0, 9.0])  # both slots occupied

    handle_signing(state, config, "team_0", (0, 1, 0))

    assert state.players[0, TEAM] == 0
    assert state.team_salaries["team_0"] == 0


def test_signing_fills_first_empty_slot_not_first_slot():
    state = make_state(players_per_team=2)
    config = make_config()
    state.teams["team_0"] = np.array([9.0, 0.0])  # slot 0 taken, slot 1 free

    handle_signing(state, config, "team_0", (0, 1, 0))

    assert state.teams["team_0"][0] == 9.0  # untouched
    assert state.teams["team_0"][1] == 4.0  # new signing landed here


# --- contract_update -------------------------------------------------------

def test_contract_update_decrements_active_contracts():
    state = make_state()
    state.players[0, TEAM] = 1
    state.players[0, CONTRACT_LEN] = 3

    contract_update(state)

    assert state.players[0, CONTRACT_LEN] == 2
    assert state.players[0, TEAM] == 1  # still signed


def test_contract_update_releases_expired_players():
    state = make_state()
    state.players[0, TEAM] = 1
    state.players[0, CONTRACT_LEN] = 1  # will hit 0 this call
    state.players[0, SALARY] = 10

    contract_update(state)

    assert state.players[0, CONTRACT_LEN] == 0
    assert state.players[0, TEAM] == 0  # released to free agency
    assert state.players[0, SALARY] == 0  # salary cleared


def test_contract_update_ignores_players_never_signed():
    state = make_state()  # all free agents, CONTRACT_LEN == 0, TEAM == 0

    contract_update(state)

    assert np.all(state.players[:, CONTRACT_LEN] == 0)
    assert np.all(state.players[:, TEAM] == 0)


# --- resolve_offers: the incumbent wins ties (2026-12-15) -----------------
# Built with the current league constructor (the helpers above use an older LeagueState signature).

def _offer_round(holder_terms, rival_terms, seed):
    """Player 0 is a free agent whose Bird rights team_0 holds. team_0 offers holder_terms and team_1
    rival_terms, both (salary, length). Returns the team id (1-indexed) he ends up on, 0 if unsigned."""
    from free_agency.constants import BIRD_TEAM, RFA_ELIGIBLE
    from free_agency.state import new_league_state
    from free_agency.contracts import resolve_offers

    config = LeagueConfig()
    agents = [f"team_{i}" for i in range(config.n_teams)]
    np.random.seed(seed)
    state = new_league_state(config, agents)
    state.players[0, TEAM] = 0
    state.players[0, BIRD_TEAM] = 1        # team_0 holds his Bird rights
    state.players[0, RFA_ELIGIBLE] = 0     # unrestricted: no offer sheet
    for team_idx, (salary, length) in enumerate([holder_terms, rival_terms]):
        state.offer_player[team_idx] = 0
        state.offer_salary_idx[team_idx] = int(np.flatnonzero(config.salary_ranges == salary)[0])
        state.offer_length_idx[team_idx] = int(np.flatnonzero(config.contract_lengths == length)[0])
    resolve_offers(state, config, np.random.default_rng(seed))
    return int(state.players[0, TEAM])


def _terms_with_equal_value():
    """Two (salary, length) pairs from the config grid with equal salary x length but different terms."""
    config = LeagueConfig()
    grid = [(s, l) for s in config.salary_ranges for l in config.contract_lengths if l < config.bird_only_length]
    for a in grid:
        for b in grid:
            if a != b and a[0] * a[1] == b[0] * b[1]:
                return a, b
    pytest.skip("no two contracts of equal value on the grid")


@pytest.mark.parametrize("seed", range(20))
def test_incumbent_wins_equal_value(seed):
    a, b = _terms_with_equal_value()
    assert _offer_round(a, b, seed) == 1


@pytest.mark.parametrize("seed", range(20))
def test_incumbent_loses_lower_value(seed):
    config = LeagueConfig()
    s, l = config.salary_ranges, config.contract_lengths
    assert _offer_round((s[1], l[0]), (s[1], l[1]), seed) == 2
