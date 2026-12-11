# Real vs simulated RAPM distribution of the active league, rolled forward from 2006-07 (no re-anchoring).
# Uses the environment's own pieces: talent_model (state-space transition, measurement, Kalman belief, rookie
# and veteran samplers), the rookie age sampler, and the exit model (scored on BELIEF, weighted draw without
# replacement, as pick_retirees).
#
# Season t: assign possessions -> simulate RAPM, update belief -> pick exits (real count) -> survivors age,
# evolve, belief predicted -> new rookies enter (real count). League size follows the real data each season.
#
# HEURISTICS / CHOICES (user-approved 2026-12-11):
#  - Possessions: the real season's possession vector, handed out (a) at random or (b) by rank of
#    theta + N(0, 2^2) league-wide (not within team).
#  - collapse_years: simple contract counter. Length drawn from the real collapse_years distribution at entry and
#    whenever a contract runs out; counts down each season; independent of talent.
#  - Turnover: exits and entries equal the real counts. All simulated entrants are rookies (real "new" players
#    also include returnees from gaps).
#  - Start: real 2006-07 players and ages; draft_year == 2006 -> rookie prior, others -> sample_vets.
#  - Recentred panel: real RAPM has unweighted mean exactly 0 each season (each stint is +1 x5 vs -1 x5, so
#    the level is unidentified and the ridge picks the sum-zero solution). The third panel subtracts each simulated
#    season's mean RAPM to impose the same normalisation.
#
# Run from initial_code/models/:  python sim_cohort_tube.py [reps]      (outputs: results/rapm_distribution/)
import sys
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from free_agency.useful_objects import talent_model as tm
from free_agency.state import age_rookies_samp

ROOT = Path(__file__).resolve().parent.parent      # initial_code/
OUT = ROOT / "results/rapm_distribution"
OUT.mkdir(parents=True, exist_ok=True)
REPS, ETA, SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 200, 2.0, 11
Q = [0.1, 0.5, 0.9]

EXIT_DIR = ROOT.parent / "free_agency_refactor/free_agency/samplers/player_exit_model"
exit_model = joblib.load(EXIT_DIR / "player_exit_model.joblib")
exit_builder = joblib.load(EXIT_DIR / "exit_feature_builder.joblib")

d = pd.read_csv(ROOT / "data/processed/own_rapm_entries.csv")
seasons = sorted(d["season"].unique())
poss_by_season = [d.loc[d.season == s, "possessions"].values for s in seasons]
ids = [set(d.player_id[d.season == s]) for s in seasons]
n_new = [len(ids[t] - ids[t - 1]) for t in range(1, len(seasons))]
n_gone = [len(ids[t - 1] - ids[t]) for t in range(1, len(seasons))]

ex = pd.read_csv(ROOT / "data/processed/exit_model_data.csv")
cy_vals = ex["collapse_years"].dropna().value_counts(normalize=True).sort_index()

first = d[d.season == seasons[0]]
age0 = first["age"].values.astype(float)
rook0 = pd.to_numeric(first["draft_year"], errors="coerce").values == 2006


def exit_risk(belief, age, cy, rookie):
    raw = pd.DataFrame({"theta": belief, "age": age, "collapse_years": cy, "is_rookie": rookie.astype(int)})
    return exit_model.predict_proba(exit_builder.transform(raw))[:, 1]


def draw_cy(n, rng):
    return rng.choice(cy_vals.index.values, size=n, p=cy_vals.values)


def assign_poss(theta, poss, mode, rng):
    if mode == "random":
        return rng.permutation(poss)
    order = np.argsort(-(theta + rng.normal(0, ETA, len(theta))))
    out = np.empty(len(theta))
    out[order] = np.sort(poss)[::-1]
    return out


def simulate(mode, rng):
    np.random.seed(rng.integers(1 << 31))                 # age_rookies_samp uses the global generator
    n = len(age0)
    th, m, v = np.empty(n), np.empty(n), np.empty(n)
    th[rook0], m[rook0], v[rook0] = tm.sample_rookies(age0[rook0], rng)
    th[~rook0], m[~rook0], v[~rook0] = tm.sample_vets((~rook0).sum(), rng)
    age, rookie, cy = age0.copy(), rook0.copy(), draw_cy(n, rng).astype(float)
    rapm_all = []
    for t in range(len(seasons)):
        poss = assign_poss(th, poss_by_season[t], mode, rng)
        m, v, rapm = tm.measure_and_update(th, m, v, poss, rng)
        rapm_all.append(rapm)
        if t == len(seasons) - 1:
            break
        risk = exit_risk(m, age, cy, rookie)
        gone = rng.choice(len(th), size=n_gone[t], replace=False, p=risk / risk.sum())
        keep = np.setdiff1d(np.arange(len(th)), gone)
        th, m, v, age, cy = th[keep], m[keep], v[keep], age[keep] + 1, cy[keep] - 1
        cy[cy <= 0] = draw_cy((cy <= 0).sum(), rng)        # contract ran out -> new contract
        th = tm.evolve(th, age, rng)
        m, v = tm.predict_belief(m, v, age)
        a_new = np.asarray(age_rookies_samp.sample(n_new[t]), dtype=float)
        th_n, m_n, v_n = tm.sample_rookies(a_new, rng)
        th, m, v = np.r_[th, th_n], np.r_[m, m_n], np.r_[v, v_n]
        age, cy = np.r_[age, a_new], np.r_[cy, draw_cy(n_new[t], rng)]
        rookie = np.r_[np.zeros(len(keep), bool), np.ones(n_new[t], bool)]
        assert len(th) == len(poss_by_season[t + 1])
    raw = np.array([np.quantile(r, Q) for r in rapm_all])                      # (T, 3)
    centred = np.array([np.quantile(r - r.mean(), Q) for r in rapm_all])       # sum-zero, as the ridge
    return raw, centred


rng = np.random.default_rng(SEED)
real = d.groupby("season")["rapm"].quantile(Q).unstack().values
runs = {mode: [simulate(mode, rng) for _ in range(REPS)] for mode in ("random", "talent")}
sims = {"random": np.stack([r[0] for r in runs["random"]]),
        "talent": np.stack([r[0] for r in runs["talent"]]),
        "talent_centred": np.stack([r[1] for r in runs["talent"]])}

rows = []
for mode, S in sims.items():
    mean, lo, hi = S.mean(0), np.quantile(S, 0.025, 0), np.quantile(S, 0.975, 0)
    for t, s in enumerate(seasons):
        for j, q in enumerate(["p10", "p50", "p90"]):
            rows.append({"possessions": mode, "season": s, "q": q, "real": real[t, j], "sim": mean[t, j],
                         "sim_lo": lo[t, j], "sim_hi": hi[t, j]})
tab = pd.DataFrame(rows)
tab.to_csv(OUT / "sim_vs_real_quantiles.csv", index=False)
print(tab.pivot_table(index="season", columns=["possessions", "q"], values="sim").round(2))
print(tab.assign(inside=(tab.real >= tab.sim_lo) & (tab.real <= tab.sim_hi))
         .groupby(["possessions", "q"])["inside"].mean().round(2))

# ---------- plot ----------
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
x = np.arange(len(seasons))
titles = {"random": "Possessions at random", "talent": "Possessions by talent rank (η = 2)",
          "talent_centred": "By talent rank, recentred to mean 0"}
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
for ax, (mode, S) in zip(axes, sims.items()):
    mean, lo, hi = S.mean(0), np.quantile(S, 0.025, 0), np.quantile(S, 0.975, 0)
    ax.fill_between(x, mean[:, 0], mean[:, 2], color=BLUE, alpha=0.15, lw=0, label="Simulated p10–p90")
    for j in range(3):
        ax.fill_between(x, lo[:, j], hi[:, j], color=BLUE, alpha=0.25, lw=0)
        ax.plot(x, mean[:, j], color=BLUE, lw=2 if j == 1 else 1.2, label="Simulated (mean, 95% of reps)" if j == 1 else None)
        ax.plot(x, real[:, j], color=INK, lw=2 if j == 1 else 1.2, marker="o", ms=3.5, label="Real" if j == 1 else None)
    ax.axhline(0, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([s[2:] for s in seasons], rotation=45, ha="right")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title(titles[mode], loc="left", color=INK); ax.set_xlabel("Season")
    for j, lab in enumerate(["p10", "median", "p90"]):
        ax.annotate(lab, (x[-1], real[-1, j]), xytext=(6, 0), textcoords="offset points", va="center", color=INK)
axes[0].set_ylabel("RAPM (points per 100 possessions)")
axes[0].legend(loc="upper left", frameon=False, fontsize=9, ncol=3, bbox_to_anchor=(0, -0.22))
fig.suptitle(f"Active league RAPM: real vs simulated from 2006-07 (state-space + exit model, {REPS} reps, "
             "real entry/exit counts)", x=0.01, ha="left", color=INK)
fig.tight_layout()
fig.savefig(OUT / "sim_vs_real_tube.png", dpi=150); fig.savefig(OUT / "sim_vs_real_tube.pdf")
