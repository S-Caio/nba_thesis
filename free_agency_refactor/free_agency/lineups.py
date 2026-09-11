from .constants import LINEUP_OPTIONS

def decode_lineup_action(action_id, n_contract_actions):
    return action_id - (n_contract_actions + 1)

def select_lineup(league, agent, action):
    if not (0 <= action < len(LINEUP_OPTIONS)):
        print(f"CRITICAL: invalid lineup action {action} for {agent}, skipping")
        return
    selected_lineup = LINEUP_OPTIONS[action]
    league.team_lineups[agent] = selected_lineup