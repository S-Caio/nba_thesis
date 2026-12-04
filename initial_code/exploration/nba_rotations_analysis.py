#%%
import pandas as pd
import numpy as np
from plotnine import *
import os

#%%
DIRECTORY = "../data/raw/season_minute_files"

all_data = []

for file in os.listdir(DIRECTORY):
    temp_df = pd.read_parquet(f"{DIRECTORY}/{file}")
    all_data.append(temp_df)

df = pd.concat(all_data)
df
#%%
rotations = {}
max_len = 0

for game_info, minutes in df.groupby(["game_id", "team"])["minutes"]:
    minu = minutes.to_list()
    rot_size = len(minu)
    if rot_size > max_len:
        print(f"Changed max len from {max_len} to {rot_size}")
        max_len = rot_size
    rotations[game_info] = sorted(minu, reverse = True)

rotations
#%%
def fill_out_list(l, target = max_len):
    while len(l) < target:
        l.append(0.0)
    return l

rotations = {gid : np.round(fill_out_list(minu)) for gid, minu in rotations.items()}
rotations
#%%
from collections import Counter

all_rotations = list(rotations.values())
counts = Counter(tuple(x) for x in all_rotations)

print("Team-games:", len(rotations))
print("Unique allocations:", len(counts))
print("Most common:")
for allocation, count in counts.most_common(10):
    print(count, allocation)
# lineup_counts = {}

# for i in range(len(rotations.values())):
#     lineup = list(rotations.values())[i]
#     if lineup in list(lineup_counts.keys()):
#         print(f"Found a new lineup! {lineup}")
#         lineup_counts[i]
#     else:
#         lineup_counts[i] = 1
               
    

# lineup_counts
    

# lineup_count = {lineup : count for lineup, count in zip(values, counts)}
# lineup_count
# from scipy.stats import mode
# values, counts = np.unique_counts()

#%%
ranked_minutes = pd.DataFrame(
    [list(x) for x in rotations.values()],
    columns=[f"rank_{i}" for i in range(1, max_len + 1)]
)

ranked_minutes.head()

summary = ranked_minutes.describe().T

summary[["25%", "50%", "75%"]]

#%%
from scipy.stats import kendalltau

median_lineup = np.array([38, 36, 33, 30, 27, 23, 20, 16, 12, 5])
team_strength_rating = np.array([18, 12, 10, 4, 5, 6, 2, 1.5, 1.3, 1.0])
median_lineup = median_lineup / median_lineup.sum()

full_strength_lineup = median_lineup @ team_strength_rating

print(f"Full linup strength = {full_strength_lineup}")

weaker_lineup = np.array([36, 33, 5, 30, 27, 23, 20, 16, 12, 38])
weaker_lineup = weaker_lineup / weaker_lineup.sum()

weaker_lineup_strength = weaker_lineup @ team_strength_rating

print(f"Weaker lineup strength = {weaker_lineup_strength}")

print(f"Relative rating: {weaker_lineup_strength / full_strength_lineup}")
print(f"Kendall tau of the same: {kendalltau(median_lineup, weaker_lineup).statistic}")

#%%
def lineup_interpolator(best_lineup, worst_lineup, weight):
    return best_lineup * weight + (1 - weight) * worst_lineup

median_lineup = np.array([38, 36, 33, 30, 27, 23, 20, 16, 12, 5])
# median_lineup = median_lineup / median_lineup.sum()
worst_lineup = median_lineup[::-1]

best = np.array([48, 48, 48, 48, 48, 0, 0, 0, 0, 0])
worst = best[::-1]


for w in reversed(np.linspace(0.0, 1.0, 21)):
    l = lineup_interpolator(median_lineup, worst_lineup, w)
    print(f"Weight: {w}\n{l}")


#%%
action = 220
n_c_act = 199

weights = np.linspace(0.0, 1.0, 21)
LINEUP_OPTIONS = []
for i, w in enumerate(weights):
    print(i, w)
    lineup = lineup_interpolator(median_lineup, worst_lineup, w)
    lineup = lineup / lineup.sum()
    print(lineup)
    LINEUP_OPTIONS.append(lineup)
    
    


print(weights)
print(LINEUP_OPTIONS)


def decode_lineup_action(action, n_contract_actions):
    return action - (n_contract_actions + 1) # +1 or +2?

def apply_lineup_action(weight_array, action, n_contract_actions, model_lineup = median_lineup, bad_lineup = worst_lineup):
    w_id = decode_lineup_action(action, n_contract_actions)
    lineup = LINEUP_OPTIONS[w_id]
    return lineup


apply_lineup_action(weights, action, n_c_act)
    


