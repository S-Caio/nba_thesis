"""
Tests for the free-agency action mask (cap, Bird rights, roster limits,
market slots) and its agreement with submit_offer.

Run:  pytest -v test_free_agency_mask.py

Setup: change PKG below to your package name (the folder that holds
constants.py / state.py / contracts.py).

Design notes
------------
* Small custom config: 4 teams, 10 players per team, salaries [1, 10, 30],
  lengths 1-4. That's 52 players, 32 market slots and 384 free-agency actions.
  players_per_team must stay 10 because new_league_state computes
  `roster @ MODEL_BEST_LINEUP` (length 10).
* Scenarios sign the *best* players first, so free agents start at player id
  28 and market slot k holds player id 28 + k. Slot != player id everywhere,
  which is what makes slot-vs-id indexing bugs visible.
* `reference_mask` is a deliberately naive, loop-based restatement of the
  rules, written independently from the vectorised mask. The mask must match
  it on hundreds of random scenarios.
"""
import importlib

import numpy as np
import pytest

PKG = "free_agency"  # <-- change me

constants = importlib.import_module(f"{PKG}.constants")
state_mod = importlib.import_module(f"{PKG}.state")
contracts = importlib.import_module(f"{PKG}.contracts")

LeagueConfig = constants.LeagueConfig
RATING, TEAM, SALARY = constants.RATING, constants.TEAM, constants.SALARY
CONTRACT_LEN, OFFERS, BIRD_TEAM = constants.CONTRACT_LEN, constants.OFFERS, constants.BIRD_TEAM
RS_PHASE = constants.RS_PHASE

new_league_state = state_mod.new_league_state
agent_to_team_id = state_mod.agent_to_team_id

decode_flat_action = contracts.decode_flat_action
make_action_mask = contracts.make_action_mask
make_free_agent_market_and_mapping = contracts.make_free_agent_market_and_mapping
submit_offer = contracts.submit_offer
FREE_AGENT_MARKER = contracts.FREE_AGENT_MARKER

N_TEAMS = 4
AGENTS = [f"team_{i}" for i in range(N_TEAMS)]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def small_config(**overrides) -> "LeagueConfig":
    kw = dict(
        n_teams=N_TEAMS,
        players_per_team=10,
        salary_cap=100.0,
        salary_ranges=np.array([1, 10, 30]),
        contract_lengths=np.arange(1, 5),
    )
    kw.update(overrides)
    return LeagueConfig(**kw)


def sign(state, config, player_id, agent, salary=None, length=2):
    """Put a player on a roster consistently (players row, roster slot, payroll)."""
    salary = config.salary_ranges[0] if salary is None else salary
    slot = np.flatnonzero(state.teams[agent] == 0.0)[0]
    state.teams[agent][slot] = state.players[player_id, RATING]
    state.players[player_id, TEAM] = agent_to_team_id(agent)
    state.players[player_id, SALARY] = salary
    state.players[player_id, CONTRACT_LEN] = length
    state.players[player_id, BIRD_TEAM] = 0
    state.team_salaries[agent] += salary


def build_league(config, roster_sizes, payrolls=None, signed_ids=None, seed=0):
    """
    Fresh league. Team i gets roster_sizes[i] players at the minimum salary,
    then its payroll is overridden to payrolls[i] (so tests can put a team
    at any point relative to the cap without building matching contracts).
    Default: the best players (ids 0..k-1) are signed, so slot != player id.
    """
    np.random.seed(seed)
    state = new_league_state(config, AGENTS)
    total = int(sum(roster_sizes))
    ids = list(range(total)) if signed_ids is None else list(signed_ids)
    cursor = 0
    for agent, size in zip(AGENTS, roster_sizes):
        for pid in ids[cursor:cursor + size]:
            sign(state, config, int(pid), agent)
        cursor += size
    if payrolls is not None:
        for agent, p in zip(AGENTS, payrolls):
            state.team_salaries[agent] = float(p)
    return state


def fa_mask(state, config, agent):
    """Free-agency portion of the mask (signing actions + NULL) as bool,
    plus the slot -> player-id mapping. Market is rebuilt fresh each call."""
    market, mapping = make_free_agent_market_and_mapping(state, config)
    full = make_action_mask(state, config, agent, market)
    return full[: config.n_free_agency_actions + 1].astype(bool), mapping


def select(config, slot=None, salary=None, length=None):
    """Indices of signing actions matching the given slot / salary / length."""
    amap = config.action_map_rs
    sel = np.ones(len(amap), dtype=bool)
    if slot is not None:
        sel &= amap[:, 0] == slot
    if salary is not None:
        sel &= config.salary_ranges[amap[:, 1]] == salary
    if length is not None:
        sel &= config.contract_lengths[amap[:, 2]] == length
    return np.flatnonzero(sel)


def n_valid_slots(mapping):
    return int((mapping != -1).sum())


def reset_offers(state):
    state.offer_player[:] = -1
    state.offer_salary_idx[:] = -1
    state.offer_length_idx[:] = -1
    state.players[:, OFFERS] = 0.0


def reference_mask(state, config, agent, mapping):
    """Naive restatement of the rules, using live state + the mapping."""
    team_id = agent_to_team_id(agent)
    roster = int((state.teams[agent] > 0).sum())
    payroll = state.team_salaries[agent]
    min_sal = config.salary_ranges[0]

    out = np.zeros(config.n_free_agency_actions + 1, dtype=bool)
    for a in range(config.n_free_agency_actions):
        slot, s_idx, _ = decode_flat_action(a, config)
        pid = mapping[slot]
        if pid == -1:
            continue                                   # empty market slot
        if state.players[pid, TEAM] != FREE_AGENT_MARKER:
            continue                                   # not actually available
        if roster >= config.players_per_team:
            continue                                   # roster full
        sal = config.salary_ranges[s_idx]
        bird = state.players[pid, BIRD_TEAM] == team_id
        if payroll + sal <= config.salary_cap or sal == min_sal or bird:
            out[a] = True
    # Current rule in your mask: passing is only legal once the roster is at
    # players_per_team - 1 or more.
    out[-1] = roster >= config.players_per_team - 1
    return out


def random_league(seed):
    """Random rosters, payrolls, cap and Bird flags, so every branch is hit."""
    rng = np.random.default_rng(seed)
    config = small_config(salary_cap=float(rng.choice([80, 100, 120])))
    sizes = rng.integers(5, 11, size=N_TEAMS)
    signed = rng.choice(config.n_players, size=int(sizes.sum()), replace=False)
    payrolls = rng.uniform(40, 140, size=N_TEAMS)
    state = build_league(config, sizes, payrolls, signed_ids=signed, seed=seed)

    fa_ids = np.flatnonzero(state.players[:, TEAM] == FREE_AGENT_MARKER)
    has_rights = rng.random(len(fa_ids)) < 0.4
    state.players[fa_ids[has_rights], BIRD_TEAM] = rng.integers(
        1, N_TEAMS + 1, size=int(has_rights.sum())
    )
    return state, config


def describe_mismatches(state, config, agent, got, want, limit=5):
    bad = np.flatnonzero(got != want)
    lines = [
        f"{agent}: {len(bad)} mismatches "
        f"(roster={int((state.teams[agent] > 0).sum())}, "
        f"payroll={state.team_salaries[agent]:.1f}, cap={config.salary_cap})"
    ]
    for a in bad[:limit]:
        if a == config.n_free_agency_actions:
            lines.append(f"  NULL action: mask={got[a]} expected={want[a]}")
        else:
            slot, s, l = decode_flat_action(a, config)
            lines.append(
                f"  action {a} (slot={slot}, salary={config.salary_ranges[s]}, "
                f"len={config.contract_lengths[l]}): mask={got[a]} expected={want[a]}"
            )
    return "\n".join(lines)


@pytest.fixture
def league():
    """4 teams x 7 players. Free agents are ids 28..51 -> slots 0..23; slots 24..31 empty."""
    config = small_config()
    state = build_league(config, [7] * N_TEAMS, payrolls=[50.0] * N_TEAMS)
    return state, config


@pytest.fixture
def over_cap_league():
    """Same, but every team is far over the cap (120 vs 100)."""
    config = small_config()
    state = build_league(config, [7] * N_TEAMS, payrolls=[120.0] * N_TEAMS)
    return state, config


# --------------------------------------------------------------------------
# 1. Structure: action encoding, market, mask layout
# --------------------------------------------------------------------------
class TestStructure:
    def test_action_map_matches_decode_flat_action(self):
        """config.action_map_rs (used by the mask) and decode_flat_action
        (used by submit_offer) must enumerate actions in the same order."""
        config = small_config()
        assert len(config.action_map_rs) == config.n_free_agency_actions
        for a in range(config.n_free_agency_actions):
            assert tuple(config.action_map_rs[a]) == decode_flat_action(a, config), a

    def test_market_rows_line_up_with_mapping(self, league):
        state, config = league
        market, mapping = make_free_agent_market_and_mapping(state, config)
        n_valid = n_valid_slots(mapping)
        assert n_valid == config.n_players - 28
        for slot in range(n_valid):
            pid = mapping[slot]
            assert pid == 28 + slot                       # slot != id by construction
            assert np.array_equal(market[slot], state.players[pid])
        for slot in range(n_valid, config.n_free_agents):
            assert mapping[slot] == -1
            assert (market[slot] == -1).all()

    def test_free_agency_layout(self, league):
        state, config = league
        market, _ = make_free_agent_market_and_mapping(state, config)
        full = make_action_mask(state, config, "team_0", market)
        assert len(full) == config.n_free_agency_actions + 1 + config.n_lineup_options
        assert (full[config.n_free_agency_actions + 1:] == 0).all()  # lineup actions illegal

    def test_regular_season_layout(self, league):
        state, config = league
        state.phase = RS_PHASE.copy()
        market, _ = make_free_agent_market_and_mapping(state, config)
        full = make_action_mask(state, config, "team_0", market)
        assert len(full) == config.n_free_agency_actions + 1 + config.n_lineup_options
        assert (full[: config.n_free_agency_actions + 1] == 0).all()  # no FA actions in-season
        assert (full[config.n_free_agency_actions + 1:] == 1).all()

    def test_unknown_phase_raises(self, league):
        state, config = league
        state.phase = np.array([1, 1], dtype=np.int32)
        market, _ = make_free_agent_market_and_mapping(state, config)
        with pytest.raises(ValueError):
            make_action_mask(state, config, "team_0", market)


# --------------------------------------------------------------------------
# 2. Salary cap
# --------------------------------------------------------------------------
class TestSalaryCap:
    def test_team_with_space_can_sign_anyone(self, league):
        state, config = league
        mask, mapping = fa_mask(state, config, "team_0")
        n_valid = n_valid_slots(mapping)
        expected_legal = n_valid * len(config.salary_ranges) * len(config.contract_lengths)
        assert mask[:-1].sum() == expected_legal

    @pytest.mark.parametrize("payroll, salary, legal", [
        (70.0, 30, True),     # lands exactly on the cap -> allowed
        (71.0, 30, False),    # 1 over -> blocked
        (90.0, 10, True),
        (91.0, 10, False),
    ])
    def test_cap_boundary(self, payroll, salary, legal):
        config = small_config()
        state = build_league(config, [7] * N_TEAMS, payrolls=[payroll] * N_TEAMS)
        mask, _ = fa_mask(state, config, "team_0")
        assert mask[select(config, slot=0, salary=salary)].all() == legal
        assert mask[select(config, slot=0, salary=salary)].any() == legal

    @pytest.mark.parametrize("payroll", [99.0, 100.0, 150.0, 500.0])
    def test_minimum_contract_always_legal(self, payroll):
        config = small_config()
        state = build_league(config, [7] * N_TEAMS, payrolls=[payroll] * N_TEAMS)
        mask, mapping = fa_mask(state, config, "team_0")
        for slot in range(n_valid_slots(mapping)):
            assert mask[select(config, slot=slot, salary=config.salary_ranges[0])].all()

    def test_over_cap_team_without_bird_only_gets_minimum_deals(self, over_cap_league):
        state, config = over_cap_league
        mask, mapping = fa_mask(state, config, "team_0")
        for slot in range(n_valid_slots(mapping)):
            assert mask[select(config, slot=slot, salary=1)].all()
            assert not mask[select(config, slot=slot, salary=10)].any()
            assert not mask[select(config, slot=slot, salary=30)].any()


# --------------------------------------------------------------------------
# 3. Bird rights
# --------------------------------------------------------------------------
class TestBirdRights:
    def test_bird_player_can_be_signed_over_the_cap_at_any_terms(self, over_cap_league):
        state, config = over_cap_league
        _, mapping = fa_mask(state, config, "team_0")
        slot = 2
        state.players[mapping[slot], BIRD_TEAM] = agent_to_team_id("team_0")
        mask, _ = fa_mask(state, config, "team_0")
        assert mask[select(config, slot=slot)].all()           # every salary x length

    def test_bird_is_per_player_not_per_team(self, over_cap_league):
        state, config = over_cap_league
        _, mapping = fa_mask(state, config, "team_0")
        state.players[mapping[2], BIRD_TEAM] = agent_to_team_id("team_0")
        mask, _ = fa_mask(state, config, "team_0")
        assert not mask[select(config, slot=3, salary=30)].any()   # someone else's FA: still blocked

    @pytest.mark.parametrize("owner", range(N_TEAMS))
    def test_only_the_rights_holder_benefits(self, over_cap_league, owner):
        """BIRD_TEAM uses the 1-indexed team id (team_i -> i + 1). Guards against
        off-by-one and against other teams borrowing someone's rights."""
        state, config = over_cap_league
        _, mapping = fa_mask(state, config, "team_0")
        slot = 4
        state.players[mapping[slot], BIRD_TEAM] = owner + 1
        for i, agent in enumerate(AGENTS):
            mask, _ = fa_mask(state, config, agent)
            can_sign_max = mask[select(config, slot=slot, salary=30)].all()
            assert can_sign_max == (i == owner), f"{agent} vs owner team_{owner}"

    def test_no_rights_marker_matches_nobody(self, over_cap_league):
        """BIRD_TEAM == 0 means 'no rights'. Team ids start at 1, so it must never match."""
        state, config = over_cap_league
        assert (state.players[:, BIRD_TEAM] == 0).all()
        for agent in AGENTS:
            assert agent_to_team_id(agent) >= 1
            mask, mapping = fa_mask(state, config, agent)
            assert not mask[select(config, salary=30)].any()

    def test_bird_flag_is_read_from_the_market_slot_not_the_player_id(self, over_cap_league):
        """
        Regression test for the slot-vs-id bug. Slot 2 holds player id 30.
        A decoy flag on player id 2 (a signed player) must not grant rights
        on slot 2, while a real flag on slot 5's player (id 33) must.
        """
        state, config = over_cap_league
        _, mapping = fa_mask(state, config, "team_0")
        assert mapping[2] == 30 and mapping[5] == 33

        state.players[2, BIRD_TEAM] = agent_to_team_id("team_0")         # decoy
        state.players[mapping[5], BIRD_TEAM] = agent_to_team_id("team_0")  # real
        mask, _ = fa_mask(state, config, "team_0")

        assert not mask[select(config, slot=2, salary=30)].any()
        assert mask[select(config, slot=5, salary=30)].all()

    def test_bird_does_not_override_full_roster(self):
        config = small_config()
        state = build_league(config, [10, 7, 7, 7], payrolls=[120.0] * N_TEAMS)
        _, mapping = fa_mask(state, config, "team_0")
        for slot in range(n_valid_slots(mapping)):
            state.players[mapping[slot], BIRD_TEAM] = agent_to_team_id("team_0")
        mask, _ = fa_mask(state, config, "team_0")
        assert not mask[:-1].any()      # nothing signable
        assert mask[-1]                 # can still pass

    def test_bird_does_not_bypass_being_signed_elsewhere(self, over_cap_league):
        """If a rights-holder's target was signed by someone else, a fresh market drops him."""
        state, config = over_cap_league
        _, mapping = fa_mask(state, config, "team_0")
        victim = int(mapping[1])
        state.players[victim, BIRD_TEAM] = agent_to_team_id("team_0")
        sign(state, config, victim, "team_1")      # signing consumes the rights (BIRD -> 0)
        mask, mapping_after = fa_mask(state, config, "team_0")
        assert victim not in mapping_after
        legal_ids = {int(mapping_after[decode_flat_action(a, config)[0]]) for a in np.flatnonzero(mask[:-1])}
        assert victim not in legal_ids


# --------------------------------------------------------------------------
# 4. Roster size and the pass (NULL) action
# --------------------------------------------------------------------------
class TestRoster:
    @pytest.mark.parametrize("n_roster", range(5, 11))
    def test_roster_limits(self, n_roster):
        config = small_config()
        state = build_league(config, [n_roster, 7, 7, 7], payrolls=[10.0] * N_TEAMS)
        mask, mapping = fa_mask(state, config, "team_0")
        valid_actions = np.flatnonzero(config.action_map_rs[:, 0] < n_valid_slots(mapping))

        assert mask[valid_actions].all() == (n_roster < config.players_per_team)
        assert mask[valid_actions].any() == (n_roster < config.players_per_team)
        # NULL rule as currently implemented: pass only at >= players_per_team - 1
        assert mask[-1] == (n_roster >= config.players_per_team - 1)

    def test_a_team_always_has_at_least_one_legal_action(self):
        """Extreme case: over the cap, no Bird rights. Minimum deals must keep the agent unstuck."""
        config = small_config()
        for roster in range(5, 11):
            state = build_league(config, [roster, 7, 7, 7], payrolls=[500.0] * N_TEAMS)
            mask, _ = fa_mask(state, config, "team_0")
            assert mask.any(), f"roster={roster}: no legal action -> agent would be stuck"


# --------------------------------------------------------------------------
# 5. Market slots and staleness
# --------------------------------------------------------------------------
class TestMarket:
    def test_empty_slots_are_illegal_even_for_minimum_contracts(self, league):
        state, config = league
        mask, mapping = fa_mask(state, config, "team_0")
        for slot in range(n_valid_slots(mapping), config.n_free_agents):
            assert not mask[select(config, slot=slot)].any()

    def test_fresh_market_never_offers_signed_players(self, league):
        state, config = league
        sign(state, config, 28, "team_1")
        sign(state, config, 31, "team_2")
        mask, mapping = fa_mask(state, config, "team_0")
        assert 28 not in mapping and 31 not in mapping
        for a in np.flatnonzero(mask[:-1]):
            pid = mapping[decode_flat_action(a, config)[0]]
            assert state.players[pid, TEAM] == FREE_AGENT_MARKER

    def test_stale_market_is_caught_by_submit_offer(self, league):
        """
        If the market is built once and a player signs mid-phase, the stale
        mask still shows him as available. submit_offer must refuse the offer
        (it reads live state). The fix belongs in the env: rebuild the market
        and mapping after every resolve_offers.
        """
        state, config = league
        market, mapping = make_free_agent_market_and_mapping(state, config)
        victim = int(mapping[0])
        sign(state, config, victim, "team_1")

        stale = make_action_mask(state, config, "team_0", market)[: config.n_free_agency_actions + 1]
        a = int(select(config, slot=0, salary=1)[0])
        assert stale[a], "mask reads the snapshot, so it still thinks slot 0 is open"

        config.strict_actions = False
        reset_offers(state)
        submit_offer(state, config, "team_0", a, mapping)
        assert state.offer_player[0] == -1, "offer for an already-signed player was recorded"


# --------------------------------------------------------------------------
# 6. Property tests: mask vs. reference, and mask vs. submit_offer
# --------------------------------------------------------------------------
SEEDS = range(25)


class TestAgainstReference:
    @pytest.mark.parametrize("seed", SEEDS)
    def test_mask_matches_reference(self, seed):
        state, config = random_league(seed)
        market, mapping = make_free_agent_market_and_mapping(state, config)
        for agent in AGENTS:
            got = make_action_mask(state, config, agent, market)[: config.n_free_agency_actions + 1].astype(bool)
            want = reference_mask(state, config, agent, mapping)
            assert np.array_equal(got, want), describe_mismatches(state, config, agent, got, want)

    def test_random_scenarios_are_not_vacuous(self):
        """Make sure the random scenarios actually reach each interesting branch."""
        bird_over_cap = cap_blocked = full_roster = under_min_roster = 0
        for seed in SEEDS:
            state, config = random_league(seed)
            _, mapping = make_free_agent_market_and_mapping(state, config)
            for agent in AGENTS:
                want = reference_mask(state, config, agent, mapping)
                roster = int((state.teams[agent] > 0).sum())
                full_roster += roster >= config.players_per_team
                under_min_roster += roster < config.players_per_team - 1
                payroll = state.team_salaries[agent]
                for a in range(config.n_free_agency_actions):
                    slot, s, _ = decode_flat_action(a, config)
                    pid = mapping[slot]
                    if pid == -1 or roster >= config.players_per_team:
                        continue
                    sal = config.salary_ranges[s]
                    over = payroll + sal > config.salary_cap and sal != config.salary_ranges[0]
                    bird = state.players[pid, BIRD_TEAM] == agent_to_team_id(agent)
                    bird_over_cap += bool(over and bird and want[a])
                    cap_blocked += bool(over and not bird and not want[a])
        assert bird_over_cap > 0 and cap_blocked > 0
        assert full_roster > 0 and under_min_roster > 0


class TestMaskVsSubmitOffer:
    @pytest.mark.parametrize("seed", range(10))
    def test_legal_actions_are_accepted_and_illegal_ones_are_not(self, seed):
        """
        The mask and submit_offer encode the same rules twice. Every action the
        mask allows must be recorded as an offer (strict mode: raising is a
        failure), and every action it forbids must record nothing.
        """
        state, config = random_league(seed)
        market, mapping = make_free_agent_market_and_mapping(state, config)

        for team_idx, agent in enumerate(AGENTS):
            mask = make_action_mask(state, config, agent, market)[: config.n_free_agency_actions + 1].astype(bool)
            for a in range(config.n_free_agency_actions):
                reset_offers(state)
                slot, s_idx, l_idx = decode_flat_action(a, config)

                if mask[a]:
                    config.strict_actions = True
                    submit_offer(state, config, agent, a, mapping)
                    assert state.offer_player[team_idx] == mapping[slot], (agent, a)
                    assert state.offer_salary_idx[team_idx] == s_idx, (agent, a)
                    assert state.offer_length_idx[team_idx] == l_idx, (agent, a)
                else:
                    config.strict_actions = False
                    submit_offer(state, config, agent, a, mapping)
                    assert state.offer_player[team_idx] == -1, (
                        f"{agent}: mask forbids action {a} but submit_offer recorded it"
                    )
        config.strict_actions = False

    def test_null_and_lineup_actions_record_no_offer(self, league):
        state, config = league
        _, mapping = make_free_agent_market_and_mapping(state, config)
        for a in (config.n_free_agency_actions,                           # NULL
                  config.n_free_agency_actions + 1,                       # first lineup action
                  config.n_free_agency_actions + config.n_lineup_options):  # last lineup action
            reset_offers(state)
            config.strict_actions = False
            submit_offer(state, config, "team_0", a, mapping)
            assert state.offer_player[0] == -1