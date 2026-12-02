from .constants import LINEUP_OPTIONS, MODEL_BEST_LINEUP, MODEL_WORST_LINEUP
from .season_runner import calc_adj_team_ratings

def decode_lineup_action(action_id, n_contract_actions):
    return action_id - (n_contract_actions + 1)

def select_lineup(league, agent, action):
    if not (0 <= action < len(LINEUP_OPTIONS)):
        print(f"CRITICAL: invalid lineup action {action} for {agent}, skipping")
        return
    selected_lineup = LINEUP_OPTIONS[action]
    league.team_lineups[agent] = selected_lineup


def make_best_lineup_dict(config):
    return {f"team_{agent_id}" : MODEL_BEST_LINEUP for agent_id in range(config.n_teams)}

def make_worst_lineup_dict(config):
    return {f"team_{agent_id}" : MODEL_BEST_LINEUP for agent_id in range(config.n_teams)}

def calc_pct_strength(league, config):
    best_lineup = make_best_lineup_dict(config)
    best_rating = calc_adj_team_ratings(state = league, 
                                        config = config, 
                                        lineup_dict = best_lineup)
    worst_lineup = make_worst_lineup_dict(config)
    worst_rating = calc_adj_team_ratings(state = league,
                                        config=config,
                                        lineup_dict=worst_lineup)
    pct_strength = {}
    for agent_id in range(config.n_teams):
        agent = f"team_{agent_id}"
        pct_strength[agent] = (league.team_adj_rating[agent] - worst_rating[agent]) / (best_rating[agent] - worst_rating[agent] + 1e-8)

    return pct_strength