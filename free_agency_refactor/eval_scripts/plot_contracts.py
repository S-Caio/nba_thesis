"""
plot_contracts.py

Contract and signing diagnostics of a policy rollout (players.parquet, written by rollout.py):
  1. When a contract expires, does the player re-sign, move to another team, go unsigned, or leave the league?
  2. Where do each season's rostered players come from?
  3. Salary against belief for new free-agent contracts, simulated vs real (contract data 2012-18).
  4. Contract lengths of new free-agent contracts by age, simulated vs real.

Players are snapshotted at the first regular-season pick of each season. Rows of players who left the league are
reused by new players, so two consecutive rows are the same person only if age went up by exactly 1 and the draft
pick is unchanged (HEURISTIC, no person id is recorded; age alone wrongly links ~4% of draftees to the previous
occupant of the row).
contract_len is the number of seasons left including the current one, so contract_len == 1 at the snapshot of
season s means the contract expires after season s (contracts.contract_update), and the team holds Bird rights.

Usage:  python eval_scripts/plot_contracts.py [--data generated_data/eval] [--out <plot folder>]
"""
import argparse
import datetime
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plotnine import (aes, facet_wrap, geom_col, geom_errorbar, geom_line, geom_point, ggplot, labs,
                      scale_fill_brewer, theme_minimal)

project_root = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(project_root / "generated_data/eval"))
ap.add_argument("--out", help="plot folder (default: eval_scripts/generated_plots/<yy_mm_dd>)",
                default=str(project_root / "eval_scripts/generated_plots" / datetime.date.today().strftime("%y_%m_%d")))
_args = ap.parse_args()
DATA = Path(_args.data)
REAL_CONTRACTS = project_root.parent / "initial_code/data/processed/contract_data_merged_cleaned.csv"
OUT = Path(_args.out) / "contracts"
OUT.mkdir(parents=True, exist_ok=True)
SIM_COLOR, REAL_COLOR = "#08306B", "#C0392B"
TIERS = ([0, 30, 90, 300, np.inf], ["top 30", "31-90", "91-300", "301+"])


def save(plot, name, width=9, height=5):
    plot.save(OUT / f"{name}.pdf", width=width, height=height, verbose=False)
    plt.close("all")


def mean_ci(frame, by, col):
    g = frame.groupby(by, observed=True)[col].agg(["mean", "std", "size"]).reset_index()
    g["lo"] = g["mean"] - 1.96 * g["std"] / np.sqrt(g["size"])
    g["hi"] = g["mean"] + 1.96 * g["std"] / np.sqrt(g["size"])
    return g


p = pd.read_parquet(DATA / "players.parquet")
# Link a person's seasons by the persistent id (rollouts from 2026-12-14 on). Older rollouts have no "uid": rows of
# `players` are reused for new people, so seasons are linked by row with the HEURISTIC "same row, age + 1 and same
# draft pick", which can mislink two undrafted players (draft pick 61) on the same row.
KEY = "uid" if "uid" in p.columns else "player"
p = p.sort_values(["episode", KEY, "season"])
p["belief_tier"] = pd.cut(p.groupby(["episode", "season"])["belief"].rank(ascending=False), TIERS[0], labels=TIERS[1])
g = p.groupby(["episode", KEY])
for c in ["team", "age", "contract_len", "draft_pick", "season"]:
    p[f"prev_{c}"] = g[c].shift(1)
    p[f"next_{c}"] = g[c].shift(-1)
if KEY == "uid":
    p["same_as_prev"] = p["prev_season"].eq(p["season"] - 1)
    p["same_as_next"] = p["next_season"].eq(p["season"] + 1)
else:
    p["same_as_prev"] = p["prev_age"].eq(p["age"] - 1) & p["prev_draft_pick"].eq(p["draft_pick"])
    p["same_as_next"] = p["next_age"].eq(p["age"] + 1) & p["next_draft_pick"].eq(p["draft_pick"])

# ===============================================================================================================
# 1. What happens when a contract expires?
# ===============================================================================================================
last = p["season"].max()
exp = p[(p["team"] >= 0) & (p["contract_len"] == 1) & (p["season"] < last)].copy()
exp["outcome"] = np.select(
    [~exp["same_as_next"], exp["next_team"].eq(exp["team"]), exp["next_team"] >= 0],
    ["left league", "re-signed", "moved team"], "unsigned")
order = ["re-signed", "moved team", "unsigned", "left league"]
exp["outcome"] = pd.Categorical(exp["outcome"], order)


def shares(frame, by):
    s = frame.groupby([by, "outcome"], observed=False).size().rename("n").reset_index()
    s["share"] = s["n"] / s.groupby(by, observed=False)["n"].transform("sum")
    return s


for by, name, xlab in [("season", "expiring_by_season", "Season the contract ended"),
                       ("belief_tier", "expiring_by_belief_tier", "Belief rank in the league (season it ended)")]:
    d = shares(exp, by)
    d[by] = d[by].astype(str) if by == "season" else d[by]
    save(ggplot(d, aes(by, "share", fill="outcome")) + geom_col()
         + scale_fill_brewer(type="qual", palette="Set2")
         + labs(title="What happens when a contract expires", x=xlab, y="Share of expiring contracts", fill="")
         + theme_minimal(), name)

summary = shares(exp, "belief_tier").pivot(index="belief_tier", columns="outcome", values="share")
summary["all"] = 1.0
overall = exp["outcome"].value_counts(normalize=True).reindex(order)
print("Expiring contracts, outcome shares overall:\n" + overall.round(3).to_string())
print("\nBy belief tier:\n" + summary[order].round(3).to_string())
print(f"Expiring contracts per league-season: {len(exp) / exp.groupby(['episode', 'season']).ngroups:.1f}")

# ===============================================================================================================
# 2. Where do rostered players come from?
# ===============================================================================================================
r = p[(p["team"] >= 0) & (p["season"] > 0)].copy()
stayed = r["same_as_prev"] & r["prev_team"].eq(r["team"])
r["source"] = np.select(
    [~r["same_as_prev"], stayed & (r["prev_contract_len"] > 1), stayed,
     r["prev_team"] >= 0],
    ["drafted", "under contract", "re-signed", "from another team"], "from unsigned pool")
src_order = ["under contract", "re-signed", "from another team", "from unsigned pool", "drafted"]
r["source"] = pd.Categorical(r["source"], src_order)
d = r.groupby(["season", "source"], observed=False).size().rename("n").reset_index()
d["share"] = d["n"] / d.groupby("season")["n"].transform("sum")
d["season"] = d["season"].astype(str)
save(ggplot(d, aes("season", "share", fill="source")) + geom_col()
     + scale_fill_brewer(type="qual", palette="Set2")
     + labs(title="Where rostered players come from (status at the first pick of the season)",
            x="Season", y="Share of rostered players", fill="") + theme_minimal(), "roster_sources")
print("\nRoster sources (all seasons):\n" + r["source"].value_counts(normalize=True).reindex(src_order)
      .round(3).to_string())

# ===============================================================================================================
# 3-4. New free-agent contracts: salary vs belief, length vs age (simulated vs real)
# ===============================================================================================================
# A new free-agent contract this season = rostered, and not under contract last season nor drafted this season.
new = r[r["source"].isin(["re-signed", "from another team", "from unsigned pool"])]
sim = pd.DataFrame({"source": "simulated", "belief": new["belief"], "salary": new["salary"],
                    "length": new["contract_len"], "age": new["age"]})
real_c = pd.read_csv(REAL_CONTRACTS)
real_c = real_c[(real_c["year_of_contract"] == 1) & (real_c["contract_type"] == "Standard")].dropna(
    subset=["theta_pred", "salary_sim", "age"])
real = pd.DataFrame({"source": "real (2012-18)", "belief": real_c["theta_pred"], "salary": real_c["salary_sim"],
                     "length": real_c["years_left_incl"], "age": real_c["age"]})
both = pd.concat([sim, real], ignore_index=True)

both["belief_bin"] = np.floor(both["belief"]) + 0.5
sal = mean_ci(both, ["source", "belief_bin"], "salary")
sal = sal[sal["size"] >= 20]
save(ggplot(sal, aes("belief_bin", "mean", color="source"))
     + geom_errorbar(aes(ymin="lo", ymax="hi"), width=0.2) + geom_line() + geom_point(aes(size="size"))
     + labs(title="Salary of new free-agent contracts by belief",
            subtitle="real: filtered belief (theta_pred) at signing, salary in sim cap units (cap = 100); "
                     "bins with n >= 20; 95% CI",
            x="Belief (1-point bins)", y="Mean salary ($M, cap = 100)", color="", size="contracts")
     + theme_minimal(), "salary_vs_belief", width=10)

both["age_bin"] = both["age"].clip(19, 38).astype(int)
ln = mean_ci(both, ["source", "age_bin"], "length")
ln = ln[ln["size"] >= 20]
save(ggplot(ln, aes("age_bin", "mean", color="source"))
     + geom_errorbar(aes(ymin="lo", ymax="hi"), width=0.3) + geom_line() + geom_point(aes(size="size"))
     + labs(title="Length of new free-agent contracts by age", subtitle="bins with n >= 20; 95% CI",
            x="Age at signing", y="Mean contract length (seasons)", color="", size="contracts")
     + theme_minimal(), "length_vs_age")

# Length of new free-agent contracts by belief tier, overall and by where the player came from
# (contract_len at the first snapshot of a new contract is the length signed)
ln_tier = new.assign(length=new["contract_len"].astype(int).astype(str) + " yr")
for by, name, width in [(["belief_tier"], "length_by_belief_tier", 9),
                        (["source", "belief_tier"], "length_by_belief_tier_and_source", 12)]:
    d = ln_tier.groupby(by + ["length"], observed=True).size().rename("n").reset_index()
    d["share"] = d["n"] / d.groupby(by, observed=True)["n"].transform("sum")
    plot = (ggplot(d, aes("belief_tier", "share", fill="length")) + geom_col()
            + scale_fill_brewer(type="seq", palette="Blues")
            + labs(title="Length of new free-agent contracts", x="Belief rank in the league (season signed)",
                   y="Share of new contracts", fill="") + theme_minimal())
    save(plot + facet_wrap("source") if "source" in by else plot, name, width=width)
print("\nNew FA contracts, length shares by belief tier (sim):\n"
      + pd.crosstab(ln_tier["belief_tier"], ln_tier["length"], normalize="index").round(3).to_string())

# Second-round picks (31-60) in their first season: only the drafting team could sign them (draft rights)
if "draft_pick" in p:
    rookies = p[(p["season"] > 0) & ~p["same_as_prev"] & p["draft_pick"].between(31, 60)]
    print(f"\nSecond-round picks signed by the drafting team in their first season: {(rookies['team'] >= 0).mean():.3f}"
          f" (n = {len(rookies)})")

new_tier = new.assign(minimum=new["salary"] <= 1)
print("\nNew FA contracts, share at the minimum salary by belief tier (sim):\n"
      + new_tier.groupby("belief_tier", observed=True)["minimum"].mean().round(3).to_string())
print(f"\nSaved plots to {OUT}")
