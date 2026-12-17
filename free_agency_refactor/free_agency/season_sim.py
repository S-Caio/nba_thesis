"""
Season simulation: schedule generation, game-by-game win simulation, and
the draft lottery. This is your existing utils.py content -- renamed
(not rewritten) so its role in the package is explicit at a glance.

reward_func also belongs conceptually here or in its own reward.py if it
grows; not included since it wasn't in the code you shared.
"""
import random
import numpy as np


def generate_exact_nba_schedule(n_teams=30):
    game_list = []

    for i in range(n_teams):
        for j in range(i + 1, n_teams):
            conf_i, conf_j = i // 15, j // 15
            div_i, div_j = i // 5, j // 5

            if conf_i != conf_j:
                num_games = 2
            elif div_i == div_j:
                num_games = 4
            else:
                num_games = 4 if (i + j) % 5 < 3 else 3

            for _ in range(num_games):
                game_list.append((i, j))

    game_list = random.sample(game_list, len(game_list))
    return game_list


def play_season(
    team_ratings,
    game_list,
    pct_to_play=1/5,
    wins=None,
    games_played=None,
    rng = None
):
    rng = np.random.default_rng() if rng is None else rng

    wins = np.zeros(len(team_ratings)) if wins is None else wins
    games_played = np.zeros(len(team_ratings)) if games_played is None else games_played

    # Number of games already simulated
    n_games_played = int(np.sum(wins))

    # Number of games to simulate in this call
    n_to_play = round(len(game_list) * pct_to_play)

    # Select the next chunk of games
    start = n_games_played
    end = min(start + n_to_play, len(game_list))

    games_to_play = game_list[start:end]

    for team_a, team_b in games_to_play:
        diff = team_ratings[team_a] - team_ratings[team_b]
        # noise = np.random.logistic(loc=0.0, scale=noise_scale)

        prob_a_wins = 1 / (1 + np.exp(-diff))

        pick_winner = rng.choice(2, size = 1, p = [prob_a_wins, 1 - prob_a_wins])
        if pick_winner == 0:
            wins[team_a] += 1
        elif pick_winner == 1:
            wins[team_b] += 1
        else:
            raise Exception(f"SOMETHING WENT WRONG WITH GAME SIMULATION! BAD VALUE PICKED: {pick_winner}")

        games_played[team_a] += 1
        games_played[team_b] += 1

    return wins, games_played


def draft_lottery(type = "old"):
    """
    NBA-style weighted lottery for the 14 non-playoff teams. Seed 0 is the
    worst record (best odds); seed 13 the best of the lottery teams.
    The lottery picks are drawn by weighted sampling without replacement, renormalizing after each draw (= the
    NBA's rule of redrawing a combination that belongs to a team already drawn). The rest follow seed order.
    "old" (1994-2018): 3 lottery picks, worst team 25% at #1 and no lower than 4th.
    "curr" (2019-): 4 lottery picks, worst three 14% each at #1, worst team no lower than 5th.
    Fix 2026-12-17: "old" drew 4 picks, a mix of the two systems.
    """
    if type == "old":
        weights = np.array([
                    250, 199, 156, 119, 88, 63, 43,
                    28, 17, 11, 8, 7, 6, 5
                ], dtype=float)
        n_lottery_picks = 3
    elif type == "curr":
        weights = np.array([
            140, 140, 140, 125, 105, 90, 75,
            60, 45, 30, 20, 15, 10, 5
        ], dtype=float)
        n_lottery_picks = 4
    else:
        raise ValueError(f"draft_lottery: unknown type {type!r}")

    remaining = list(range(14))
    remaining_weights = weights.copy()
    lottery_winners = []

    for _ in range(n_lottery_picks):
        probs = remaining_weights / remaining_weights.sum()
        winner_idx = np.random.choice(len(remaining), p=probs)
        winner = remaining.pop(winner_idx)
        lottery_winners.append(winner)
        remaining_weights = np.delete(remaining_weights, winner_idx)

    rest = sorted(remaining)
    draft_order = lottery_winners + rest
    order_dict = {seed: pick + 1 for pick, seed in enumerate(draft_order)}

    return draft_order, order_dict


def seed_position(position):
    return 30 - position
