"""
Everything about a player's contract lifecycle: signing a free agent,
and the annual decay/expiration pass.

These are pure-ish functions (they mutate the LeagueState passed in, but
take no hidden dependencies) which makes them trivial to unit test:
build a small fake LeagueState, call the function, assert on the result.
No PettingZoo env required.
"""
import numpy as np

from .constants import LeagueConfig, RATING, TEAM, CONTRACT_LEN, SALARY, OFFERS, BIRD_TEAM, BELIEF, RS_PHASE, FREE_AGENCY_PHASE, RFA_ELIGIBLE
from .state import LeagueState, agent_to_team_id
from .rosters import roster_size


# Constants for action decoding
ACTION_PLAYER_ID = 0
ACTION_SALARY = 1
ACTION_CONTRACT_LENGTH = 2

FREE_AGENT_MARKER = 0
INVALID_MARKER = -1


def decode_flat_action(action_idx: int, config: LeagueConfig) -> tuple[int, int, int]:
    """
    Decodes a single flat scalar action back into discrete choices
    without needing to look up a giant array in memory.
    """
    n_salaries = len(config.salary_ranges)
    n_lengths = len(config.contract_lengths)
    
    # Standard multi-dimensional index unraveling
    # Block size for each player combination
    player_stride = n_salaries * n_lengths
    
    player_idx = action_idx // player_stride
    remainder = action_idx % player_stride
    
    salary_idx = remainder // n_lengths
    length_idx = remainder % n_lengths
    
    return int(player_idx), int(salary_idx), int(length_idx)


def has_pending_sheets(state) -> bool:
    return bool((state.sheet_team > 0).any())


def flat_action(slot: int, salary_idx: int, length_idx: int, config: LeagueConfig) -> int:
    """Inverse of decode_flat_action."""
    n_salaries, n_lengths = len(config.salary_ranges), len(config.contract_lengths)
    return int(slot) * n_salaries * n_lengths + int(salary_idx) * n_lengths + int(length_idx)


def make_action_mask_matching(state, config, team, free_agent_mapping):
    """Matching step (Bird matching, 2026-12-13): the only legal non-pass actions are, for each pending offer sheet
    on a player whose Bird rights `team` holds, that player at the sheet's exact salary and length (= match).
    Pass (= decline all of this team's pending sheets) is always legal. Every other team may only pass.
    A holder can match only if its roster has room after the sheets it holds AS A RIVAL (those players join it
    if their own holders decline)."""
    mask = np.zeros(config.n_free_agency_actions + 1, dtype=np.int64)
    mask[-1] = 1
    team_id = agent_to_team_id(team)
    if roster_size(state, team) + int((state.sheet_team == team_id).sum()) >= config.players_per_team:
        return mask
    for slot, pid in enumerate(free_agent_mapping):
        if pid >= 0 and state.sheet_team[pid] > 0 and state.players[pid, BIRD_TEAM] == team_id:
            s_idx = int(np.flatnonzero(config.salary_ranges == state.players[pid, SALARY])[0])
            l_idx = int(np.flatnonzero(config.contract_lengths == state.players[pid, CONTRACT_LEN])[0])
            mask[flat_action(slot, s_idx, l_idx, config)] = 1
    return mask


def make_action_mask_free_agency(state, config, team, free_agent_market, free_agent_mapping):
    if has_pending_sheets(state):
        return make_action_mask_matching(state, config, team, free_agent_mapping)
    salary = state.team_salaries[team]
    team_id = agent_to_team_id(team)

    action_map_rs = config.action_map_rs

    player_id_actions = action_map_rs[:, ACTION_PLAYER_ID].astype(int)
    has_bird = free_agent_market[player_id_actions, BIRD_TEAM] == team_id

    salary_values = config.salary_ranges[action_map_rs[:, ACTION_SALARY]]
    
    min_salary = config.salary_ranges[0]
    is_min_contract = (salary_values == min_salary)

    under_cap = (salary + salary_values) <= config.salary_cap
    salary_mask = (
        (under_cap) | (is_min_contract) | (has_bird)
    ) 

    # The longest contract is reserved for the incumbent (Bird rights)
    length_values = config.contract_lengths[action_map_rs[:, ACTION_CONTRACT_LENGTH]]
    salary_mask = salary_mask & ((length_values < config.bird_only_length) | has_bird)
    # Minimum-salary contracts are capped at min_salary_max_length seasons (NBA minimum exception: 2 years)
    salary_mask = salary_mask & (~is_min_contract | (length_values <= config.min_salary_max_length))

    # Check to see if signing the player doesn't take the team above the maximum number of players
    num_players = roster_size(state, team)
    if num_players + 1 <= config.players_per_team:
        num_players_mask = np.ones_like(salary_mask)
    else:
        num_players_mask = np.zeros_like(salary_mask)


    # Check if spot in free agency is actually invalid
    player_exists_mask = np.where(free_agent_market[player_id_actions, TEAM] != INVALID_MARKER, 1, 0)

    # Second-round picks: only the team holding the draft rights may bid on them, while that team has room.
    # HEURISTIC (2026-12-11): rights lapse once the holder's roster is full; otherwise a pick nobody may sign
    # could leave a team that must fill its roster without a legal signing.
    slot_rights = np.where(free_agent_mapping >= 0, state.draft_rights[free_agent_mapping], 0)
    rights_ok = (slot_rights == 0) | (slot_rights == team_id) | _holder_full(state, config, slot_rights)
    player_exists_mask = player_exists_mask & rights_ok[player_id_actions]

    # Check to see if player is in the market
    # player_id_actions = action_map_rs[:, ACTION_PLAYER_ID].astype(int)
    # free_agent_market = make_free_agent_market(state, config)
    # available_players_mask = np.where(free_agent_market[player_id_actions, TEAM] == FREE_AGENT_MARKER, 1, 0)

    # mask_all = num_players_mask & salary_mask & available_players_mask
    mask_all = num_players_mask & salary_mask & player_exists_mask
    # 2026-12-11: the league has exactly as many players as roster slots, so every team must fill its roster: pass
    # only when full. Fallback: pass also when no signing is legal (it can only happen while the remaining free
    # agents are draft picks whose holders still have room; the holders must sign or fill, so this ends).
    can_pass = (num_players >= config.players_per_team) or not mask_all.any()
    return np.append(mask_all, int(can_pass))


def _holder_full(state, config, holder_ids):
    """True where the team with id holder_ids (1-indexed; 0 = none) has a full roster."""
    counts = np.bincount(state.players[:, TEAM].astype(int), minlength=config.n_teams + 1)
    return (holder_ids > 0) & (counts[holder_ids] >= config.players_per_team)

def make_action_mask(state, config, team, free_agent_market, free_agent_mapping):
    if (state.phase == FREE_AGENCY_PHASE).all(): # Free Agency
        action_mask = make_action_mask_free_agency(state, config, team, free_agent_market, free_agent_mapping)
        phase_illegal_actions = np.zeros(config.n_lineup_options)

        action_mask = np.append(action_mask, phase_illegal_actions)

    elif (state.phase == RS_PHASE).all(): # In-season
        action_mask = np.ones(config.n_lineup_options)
        phase_illegal_actions = np.zeros((config.n_free_agency_actions + 1)) 

        action_mask = np.append(phase_illegal_actions, action_mask) # Now what goes first is phase_illegal_actions, which outlaws free-agency moves
    else:
        raise ValueError(f"make_action_mask: unrecognized phase {state.phase!r} for team {team}")
    
    return action_mask



def handle_signing(state: LeagueState, config: LeagueConfig, agent: str, action) -> None:
    """
    Attempt to sign a free agent for `agent`. `action` is (player_id,
    salary_idx, contract_len_idx) as decoded from the MultiDiscrete action.
    No-ops (silently) if any guard clause fails -- mirrors the original
    "wasted turn" semantics.
    """

    # Skip if action is the "NULL" action
    if action == config.n_free_agency_actions:
        return

    player_id, salary_idx, contract_len_idx = decode_flat_action(action, config)
    offered_salary = config.salary_ranges[salary_idx]
    chosen_length = config.contract_lengths[contract_len_idx]

    # --- GUARD CLAUSES ---
    if state.players[player_id, TEAM] != FREE_AGENT_MARKER:
        return  # already signed elsewhere


    min_salary = config.salary_ranges[0]
    is_min_contract = (offered_salary == min_salary)

    # Block the signing if it exceeds the cap, UNLESS it's a minimum exception contract
    if (state.team_salaries[agent] + offered_salary > config.salary_cap) and not is_min_contract:
        return  # would break the cap
    # if state.team_salaries[agent] + offered_salary > config.salary_cap:
    #     return  # would break the cap

    if roster_size(state, agent) >= config.players_per_team:
        return  # roster full

    # --- EXECUTE SIGNING --- (roster views are refreshed by rosters.rebuild_rosters)
    state.team_salaries[agent] += offered_salary

    agent_numeric_idx = int(agent.split("_")[1])
    state.players[player_id, TEAM] = agent_numeric_idx + 1
    state.players[player_id, CONTRACT_LEN] = chosen_length
    state.players[player_id, SALARY] = offered_salary


def make_free_agent_market_and_mapping(league, config):
    """The free-agent market (rows of `players`, best BELIEF first; empty slots are -1) and the mapping
    market slot -> row of `players` (-1 for empty slots). Both come from the same ordered id list.

    Ordered by BELIEF, never by true RATING: the slot order is visible to agents. The random permutation
    breaks ties at random: rookies' belief is the age-only prior, so same-age rookies tie, and `players`
    starts sorted by true RATING, so a stable sort alone would order tied rookies by true talent.
    If there are more free agents than slots, the lowest-belief ones are left out."""
    ids = np.flatnonzero(league.players[:, TEAM] == FREE_AGENT_MARKER)
    ids = np.random.permutation(ids)
    ids = ids[np.argsort(-league.players[ids, BELIEF], kind="stable")][:config.n_free_agents]

    free_agent_market = -np.ones((config.n_free_agents, league.players.shape[1]))
    free_agent_market[:len(ids)] = league.players[ids]
    mapping = np.full(config.n_free_agents, -1, dtype=np.int32)
    mapping[:len(ids)] = ids

    return free_agent_market, mapping


def occlude_column(market: np.ndarray, col_idx: int) -> np.ndarray:
    """
    Returns a copy of `market` with `col_idx` removed entirely (not
    zeroed/filled) -- shrinks the column dimension by one. Use this on the
    agent-facing free_agents array only; leave league.players untouched so
    internal logic (draft, development, etc.) still has real POTENTIAL.
    """
    return np.delete(market, col_idx, axis=1)

class IllegalActionError(RuntimeError):
    pass

def _reject(config, msg: str) -> bool:
    if getattr(config, "strict_actions", False):
        raise IllegalActionError(msg)
    return False   # env can count this and surface it in `info`

def submit_offer(state, config, agent, action, free_agent_mapping) -> bool:
    if action == config.n_free_agency_actions:
        return True  # NULL is a legal pass
    if action > config.n_free_agency_actions:
        return _reject(config, f"{agent}: lineup action {action} chosen during free agency")

    fa_slot, salary_idx, contract_len_idx = decode_flat_action(action, config)
    player_id = free_agent_mapping[fa_slot]
    ctx = f"{agent}: action={action} slot={fa_slot} player={player_id}"

    if player_id == -1:
        return _reject(config, f"{ctx}: empty market slot")

    offered_salary = config.salary_ranges[salary_idx]

    if state.players[player_id, TEAM] != FREE_AGENT_MARKER:
        return _reject(config, f"{ctx}: player already signed by team {state.players[player_id, TEAM]}")

    rights = state.draft_rights[player_id]
    if rights != 0 and rights != agent_to_team_id(agent) and not _holder_full(state, config, np.array([rights]))[0]:
        return _reject(config, f"{ctx}: draft rights held by team {rights}")

    has_bird = state.players[player_id, BIRD_TEAM] == agent_to_team_id(agent)
    if config.contract_lengths[contract_len_idx] >= config.bird_only_length and not has_bird:
        return _reject(config, f"{ctx}: {config.bird_only_length}-year contracts need Bird rights")
    is_min_contract = offered_salary == config.salary_ranges[0]
    if is_min_contract and config.contract_lengths[contract_len_idx] > config.min_salary_max_length:
        return _reject(config, f"{ctx}: minimum-salary contracts last at most {config.min_salary_max_length} years")
    payroll = state.team_salaries[agent]
    if payroll + offered_salary > config.salary_cap and not (is_min_contract or has_bird):
        return _reject(config, f"{ctx}: breaks cap (payroll={payroll}, offer={offered_salary}, "
                               f"min={is_min_contract}, bird={has_bird})")

    if roster_size(state, agent) >= config.players_per_team:
        return _reject(config, f"{ctx}: roster full")

    team_idx = int(agent.split("_")[1])
    state.offer_player[team_idx] = player_id
    state.offer_salary_idx[team_idx] = salary_idx
    state.offer_length_idx[team_idx] = contract_len_idx
    state.players[player_id, OFFERS] += 1
    return True


def resolve_offers(state: LeagueState, config: LeagueConfig, rng: np.random.Generator) -> None:
    """
    Called once per round (all teams have acted). Each player goes to
    the highest bidder (salary x length). Ties: the incumbent (the team holding
    his Bird rights) wins (user decision 2026-12-15); other ties are broken
    randomly. Losing offers are simply discarded -- the team's turn was spent,
    nothing else happens.
    """
    made = state.offer_player >= 0
    if not np.any(made):
        return

    team_idxs = np.nonzero(made)[0]
    player_ids = state.offer_player[team_idxs]
    salaries = config.salary_ranges[state.offer_salary_idx[team_idxs]]
    lengths = config.contract_lengths[state.offer_length_idx[team_idxs]]
    guaranteed_value = salaries * lengths


    # Sort by value desc; among equal values the incumbent (Bird holder) first, then a random float.
    is_incumbent = state.players[player_ids, BIRD_TEAM] == team_idxs + 1
    tiebreak = rng.random(len(team_idxs))
    order = np.lexsort((tiebreak, ~is_incumbent, -guaranteed_value))   # False (incumbent) sorts first

    signed_players = set()
    for i in order:
        pid = int(player_ids[i])
        if pid in signed_players:
            continue  # a higher (or tie-won) offer already took this player
        signed_players.add(pid)

        team_idx = int(team_idxs[i])
        agent = f"team_{team_idx}"

        if roster_size(state, agent) >= config.players_per_team:
            continue  # defensive: shouldn't happen, checked at submission

        # Restricted free agency (user decisions 2026-12-13): a rival winning a player coming off his FIRST-ROUND
        # ROOKIE DEAL (RFA_ELIGIBLE), whose Bird rights the drafting team holds, gets an OFFER SHEET. The player
        # stays a free agent with the sheet's terms in CONTRACT_LEN / SALARY; the holder matches or declines in the
        # next env step (a separate matching step, resolve_matches). Veterans are unrestricted: their Bird holder
        # keeps only the cap exemption and the 5th year.
        holder = state.players[pid, BIRD_TEAM]
        if state.players[pid, RFA_ELIGIBLE] and holder > 0 and holder != team_idx + 1:
            state.sheet_team[pid] = team_idx + 1
            state.players[pid, CONTRACT_LEN] = lengths[i]
            state.players[pid, SALARY] = salaries[i]
            continue

        # Roster views (state.teams etc.) are refreshed by rosters.rebuild_rosters after this call
        state.team_salaries[agent] += salaries[i]

        state.players[pid, TEAM] = team_idx + 1
        state.players[pid, BIRD_TEAM] = 0.0
        state.players[pid, RFA_ELIGIBLE] = 0.0
        state.players[pid, CONTRACT_LEN] = lengths[i]
        state.players[pid, SALARY] = salaries[i]

    # Clear buffers for next round
    state.offer_player[:] = -1
    state.offer_salary_idx[:] = -1
    state.offer_length_idx[:] = -1

    state.players[:, OFFERS] = 0.0 


def _sign(state, pid: int, team_id: int) -> None:
    """Sign free agent `pid` to team `team_id` (1-indexed) at the terms already in his CONTRACT_LEN / SALARY."""
    state.players[pid, TEAM] = team_id
    state.players[pid, BIRD_TEAM] = 0.0
    state.team_salaries[f"team_{team_id - 1}"] += state.players[pid, SALARY]
    state.sheet_team[pid] = 0
    state.players[pid, RFA_ELIGIBLE] = 0.0


def resolve_matches(state: LeagueState, config: LeagueConfig, actions: dict, free_agent_mapping) -> None:
    """Matching step (Bird matching, 2026-12-13). Each Bird holder with pending offer sheets either matches ONE of
    them (signs the player at the sheet's terms; Bird rights allow going over the cap) or passes, which declines
    all of its remaining sheets: those players sign with the rivals at the sheet's terms. A holder that matched
    and still has sheets decides on them in a further matching step. Sheets the holder cannot act on (player
    outside the visible market) are declined. Actions not legal in the matching mask count as a pass."""
    for agent, action in actions.items():
        team_id = agent_to_team_id(agent)
        mine = np.flatnonzero((state.sheet_team > 0) & (state.players[:, BIRD_TEAM] == team_id))
        if len(mine) == 0:
            continue
        legal = make_action_mask_matching(state, config, agent, free_agent_mapping)
        if action is not None and action < config.n_free_agency_actions and legal[action]:
            slot, _, _ = decode_flat_action(action, config)
            _sign(state, int(free_agent_mapping[slot]), team_id)                       # match
            visible = set(free_agent_mapping[free_agent_mapping >= 0].tolist())
            for pid in mine:                                                            # unseen sheets: declined
                if state.sheet_team[pid] > 0 and pid not in visible:
                    _sign(state, int(pid), int(state.sheet_team[pid]))
        else:
            for pid in mine:                                                            # pass: decline all
                _sign(state, int(pid), int(state.sheet_team[pid]))
    # Holders that did not act in this step (not among `actions`) decline
    for pid in np.flatnonzero(state.sheet_team > 0):
        holder = int(state.players[pid, BIRD_TEAM])
        if f"team_{holder - 1}" not in actions:
            _sign(state, int(pid), int(state.sheet_team[pid]))


def contract_update(state: LeagueState) -> None:
    """Dwindle every signed player's remaining contract length by one season;
    release anyone whose contract just hit zero back to the open market."""
    signed_mask = state.players[:, CONTRACT_LEN] > 0
    state.players[signed_mask, CONTRACT_LEN] -= 1

    expired_mask = (state.players[:, CONTRACT_LEN] == 0) & (state.players[:, TEAM] != 0)
    state.players[expired_mask, BIRD_TEAM] = state.players[expired_mask, TEAM]
    state.players[expired_mask, TEAM] = 0.0
    state.players[expired_mask, SALARY] = 0.0


def update_bird_at_the_end_of_free_agency(state: LeagueState) -> None:
    """
    If player remains unsigned at the end of Free Agency, BIRD rights are gone, and so are the draft rights to
    unsigned second-round picks (they become ordinary free agents next offseason).
    """
    unsigned_mask = state.players[:, CONTRACT_LEN] == 0
    state.players[unsigned_mask, BIRD_TEAM] = 0.0
    state.players[unsigned_mask, RFA_ELIGIBLE] = 0.0   # an unsigned restricted free agent becomes unrestricted
    state.draft_rights[:] = 0


def compute_cap_projection(league: LeagueState, agent: str, horizon: int) -> np.ndarray:
    """Committed cap hit for a team's currently-signed roster, `horizon` seasons
    ahead. Deterministic given current contracts — does NOT include future
    free-agent signings, so this is a floor on next season's spend, not a
    total. Recompute every step; signings change TEAM/SALARY mid-round."""
    team_idx = agent_to_team_id(agent)
    is_mine = league.players[:, TEAM] == team_idx
    contract_len = league.players[:, CONTRACT_LEN]
    salary = league.players[:, SALARY]

    projection = np.zeros(horizon, dtype=np.float32)
    for h in range(1, horizon + 1):
        still_under_contract = is_mine & (contract_len > h)
        projection[h - 1] = salary[still_under_contract].sum()
    return projection