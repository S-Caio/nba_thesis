"""How long do drafted rookies stay with the team they first played for, by draft position?

Data
- Game logs: data/raw/PlayerStatistics.csv (regular season + playoffs), to identify each player's teams by season.
- Draft year and pick: data/raw/bio/bio_*.parquet (leaguedashplayerbiostats, seasons 2006-07 to 2017-18).

Definitions
- Sample: players drafted 2006-2015 who played at least one NBA game. Data run to 2025-26, so every draft class
  is followed for at least 11 seasons.
- First team: the team of the player's first NBA game. It is the team that signed him, which handles draft-night
  trades. Players stashed abroad count from their first NBA season.
- Total stay: seasons from the first NBA season to the last season he played for the first team, before he first
  played for another team. Seasons without games (injury) inside that span count; a mid-season trade season
  counts as a season with the team. Players still with their first team in 2025-26 are right-censored (marked).
- Rookie-contract stay: min(total stay, 4), FIRST ROUND ONLY. ASSUMPTION: the rookie scale contract is 4 seasons
  (2 guaranteed + 2 team options) under the 2005, 2011 and 2017 CBAs; per-player contract data are too sparse to
  measure it. Second-round picks have no scale contract, so they have no rookie-contract measure.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = Path(__file__).resolve().parent.parent / "results" / "draft_tenure"
OUT.mkdir(parents=True, exist_ok=True)
LAST_SEASON = 2025          # 2025-26 season (start year)
ROOKIE_SCALE_YEARS = 4

# ---- game logs -> player x season x team
g = pd.read_csv(DATA / "raw/PlayerStatistics.csv", usecols=["personId", "gameDateTimeEst", "playerteamId", "gameType"])
# Real franchises only: All-Star / exhibition teams carry other ids (e.g. 1610616xxx) and would end a stay
g = g[g.gameType.isin(["Regular Season", "Playoffs"]) & g.playerteamId.between(1610612737, 1610612766)].copy()
d = pd.to_datetime(g.gameDateTimeEst)
# Season start year: Oct-Dec games open a season; the 2020 bubble ran into Oct 2020 but belongs to 2019-20.
g["season"] = np.where((d.dt.month >= 10) & ~((d.dt.year == 2020) & (d.dt.month == 10)), d.dt.year, d.dt.year - 1)
g["date"] = d
g = g.sort_values(["personId", "date"])

# ---- draft info
bio = pd.concat([pd.read_parquet(p) for p in sorted((DATA / "raw/bio").glob("bio_*.parquet"))])
bio = bio[bio.DRAFT_NUMBER != "Undrafted"].drop_duplicates("PLAYER_ID")
bio["draft_year"] = pd.to_numeric(bio.DRAFT_YEAR, errors="coerce")
bio["pick"] = pd.to_numeric(bio.DRAFT_NUMBER, errors="coerce")
bio = bio[bio.draft_year.between(2006, 2015) & bio.pick.between(1, 60)]

rows = []
for pid, gp in g[g.personId.isin(bio.PLAYER_ID)].groupby("personId", sort=False):
    first_team, first_season = gp.playerteamId.iloc[0], gp.season.iloc[0]
    other = gp[gp.playerteamId != first_team]
    before = gp[gp.date < other.date.iloc[0]] if len(other) else gp
    last_season = before.season.max()
    rows.append({"player_id": pid, "first_season": first_season, "stay": last_season - first_season + 1,
                 "censored": len(other) == 0 and gp.season.max() == LAST_SEASON})
t = pd.DataFrame(rows).merge(bio[["PLAYER_ID", "PLAYER_NAME", "draft_year", "pick"]],
                             left_on="player_id", right_on="PLAYER_ID")
t = t[t.first_season >= t.draft_year]
t["round"] = np.where(t.pick <= 30, 1, 2)
t["rookie_stay"] = np.where(t["round"] == 1, np.minimum(t.stay, ROOKIE_SCALE_YEARS), np.nan)
t.to_csv(OUT / "draft_tenure.csv", index=False)

bins = [0, 5, 10, 15, 20, 25, 30, 40, 50, 60]
labels = ["1-5", "6-10", "11-15", "16-20", "21-25", "26-30", "31-40", "41-50", "51-60"]
t["group"] = pd.cut(t.pick, bins, labels=labels)
summ = t.groupby("group", observed=True).agg(
    n=("stay", "size"), mean_stay=("stay", "mean"), median_stay=("stay", "median"),
    censored=("censored", "sum"), mean_rookie_stay=("rookie_stay", "mean"),
    full_rookie_deal=("rookie_stay", lambda x: (x == ROOKIE_SCALE_YEARS).mean() if x.notna().any() else np.nan))
summ.round(2).to_csv(OUT / "draft_tenure_summary.csv")
print(summ.round(2).to_string())
print(f"players: {len(t)}, censored (still with first team in 2025-26): {int(t.censored.sum())}")

# ---- figure: box plots by pick group, total stay vs rookie-contract stay
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "font.family": "sans-serif"})
fig, ax = plt.subplots(figsize=(10, 5.2))
x = np.arange(len(labels))
w = 0.34
def box(data, pos, color):
    b = ax.boxplot(data, positions=pos, widths=w, patch_artist=True, showfliers=True, showmeans=True,
                   medianprops=dict(color=INK, linewidth=1.5),
                   meanprops=dict(marker="o", markerfacecolor="white", markeredgecolor=INK, markersize=5),
                   whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED),
                   flierprops=dict(marker="o", markersize=3, markerfacecolor=MUTED, markeredgecolor="none", alpha=0.5))
    for patch in b["boxes"]:
        patch.set(facecolor=color, edgecolor="white", linewidth=2, alpha=0.9)
    return b
first = [i for i, l in enumerate(labels) if bins[i + 1] <= 30]
ymax = int(t.stay.max()) + 1
b1 = box([t.loc[t.group == l, "stay"] for l in labels], x - np.where(np.isin(x, first), w / 2 + 0.02, 0), BLUE)
b2 = box([t.loc[t.group == l, "rookie_stay"] for l in labels[:len(first)]], x[first] + w / 2 + 0.02, ORANGE)
for i, l in enumerate(labels):
    ax.text(x[i], -1.1, f"n={int((t.group == l).sum())}", ha="center", va="top", fontsize=8, color=MUTED)
ax.axvline(len(first) - 0.5, color=GRID, linewidth=1.5)
ax.text(len(first) - 0.45, ymax - 0.6, "2nd round: no rookie-scale contract", fontsize=8,
        color=MUTED, va="top")
ax.set_xticks(x, labels)
ax.set_xlabel("Draft position", labelpad=18)
ax.set_ylabel("Seasons with first team")
ax.set_ylim(-1.6, ymax)
ax.set_yticks(range(0, ymax + 1, 2))
ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend([b1["boxes"][0], b2["boxes"][0]],
          ["Total stay", f"Stay on rookie contract (incl. options; capped at {ROOKIE_SCALE_YEARS})"],
          frameon=False, loc="upper right", bbox_to_anchor=(1, 1.12), ncol=2, fontsize=9)
ax.set_title("How long drafted players stay with their first team, NBA drafts 2006-2015",
             loc="left", fontsize=12, color=INK, pad=28)
fig.text(0.01, 0.005, "First team = team of first NBA game. Box: quartiles; line: median; dot: mean; whiskers 1.5 IQR. "
         f"{int(t.censored.sum())} players still with their first team in 2025-26 (censored).\n"
         "Rookie contract assumed 4 seasons (2 guaranteed + 2 team options).",
         fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(OUT / "draft_tenure_by_pick.pdf")
fig.savefig(OUT / "draft_tenure_by_pick.png", dpi=150)
