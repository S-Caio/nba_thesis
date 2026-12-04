#%%
# Builds our own single-season RAPM from play-by-play, replacing DARKO WOWY RAPM
# (which is a two-sided smoothed rating and so unusable as a per-season measurement).
#
# Pipeline: download pbp -> reconstruct lineups -> stints -> ridge per season (one lambda for all seasons).
# Regular season only. Net RAPM only.
#
# Source: stats.nba.com play-by-play mirrored at github.com/shufinskiy/nba_data
# (file nbastats_YYYY = season YYYY-(YY+1)).
import io
import lzma
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("../data/raw/pbp")
FIRST_SEASON, LAST_SEASON = 2006, 2017          # 2006-07 ... 2017-18
URL = "https://github.com/shufinskiy/nba_data/raw/main/datasets/nbastats_{}.tar.xz"

PBP_COLS = ["GAME_ID", "EVENTNUM", "EVENTMSGTYPE", "EVENTMSGACTIONTYPE", "PERIOD", "PCTIMESTRING",
            "HOMEDESCRIPTION", "NEUTRALDESCRIPTION", "VISITORDESCRIPTION", "SCORE",
            "PERSON1TYPE", "PLAYER1_ID", "PLAYER1_NAME", "PLAYER1_TEAM_ID",
            "PERSON2TYPE", "PLAYER2_ID", "PLAYER2_NAME", "PLAYER2_TEAM_ID",
            "PERSON3TYPE", "PLAYER3_ID", "PLAYER3_NAME", "PLAYER3_TEAM_ID"]


def season_label(year):
    return f"{year}-{str(year + 1)[2:]}"


def download_season(year):
    """Download one season's pbp and store the columns we need as parquet."""
    out = RAW_DIR / f"pbp_{season_label(year)}.parquet"
    if out.exists():
        return out
    raw = urllib.request.urlopen(URL.format(year)).read()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith(".csv"))
        df = pd.read_csv(tar.extractfile(member), usecols=PBP_COLS)
    df.to_parquet(out, index=False)
    return out


#%%
RAW_DIR.mkdir(parents=True, exist_ok=True)
for year in range(FIRST_SEASON, LAST_SEASON + 1):
    path = download_season(year)
    print(season_label(year), path, pd.read_parquet(path, columns=["GAME_ID"])["GAME_ID"].nunique(), "games")


#%%
# ---------------- LINEUPS AND STINTS ----------------
# A stint is a stretch with the same 10 players on the floor. For each stint we record
# both teams' points and possessions.
#
# HEURISTIC (period starters): pbp does not list who starts a period. A player is a starter if
#   his first substitution in the period is being subbed OUT, or he has no substitution but
#   appears in a non-bench event. Periods that do not resolve to 5 v 5 are dropped (~0.25%;
#   a player who played the whole period without a single logged event).
# HEURISTIC (possessions): a possession starts whenever the team "with the ball" changes, judged
#   from shots, free throws, turnovers and rebounds. And-ones, FT trips and offensive rebounds
#   need no special case. Technical FTs are ignored (possession does not change).
#   A possession is credited to the stint in which it starts.

SUB, SHOT_MADE, SHOT_MISS, FT, REB, TOV, EJECTION = 8, 1, 2, 3, 4, 5, 11
TECH_FOUL_ACTIONS = [11, 12, 13, 16, 18, 19, 25, 30]     # technical/double-technical/delay fouls


def clock_seconds(s):
    m, sec = s.split(":")
    return int(m) * 60 + int(sec)


def prepare_events(df):
    """Sort events chronologically. EVENTNUM alone is NOT chronological (subs are often logged late)."""
    df = df.copy()
    df["secs"] = df["PCTIMESTRING"].map(clock_seconds)
    df = df.sort_values(["GAME_ID", "PERIOD", "secs", "EVENTNUM"], ascending=[True, True, False, True])
    # Team of the acting side: player's team, or the team id itself for team rebounds/turnovers
    df["team1"] = df["PLAYER1_TEAM_ID"].fillna(df["PLAYER1_ID"].where(df["PERSON1TYPE"].isin([2, 3])))
    df["bench_event"] = (df["EVENTMSGTYPE"] == EJECTION) | (
        (df["EVENTMSGTYPE"] == 6) & df["EVENTMSGACTIONTYPE"].isin(TECH_FOUL_ACTIONS))
    desc = (df["HOMEDESCRIPTION"].fillna("") + df["VISITORDESCRIPTION"].fillna(""))
    df["tech_ft"] = (df["EVENTMSGTYPE"] == FT) & desc.str.contains("Technical", case=False)
    return df


def period_starters(ev):
    """Return {player_id: team_id} of inferred starters (see HEURISTIC above)."""
    first_sub, team = {}, {}
    for r in ev[ev["EVENTMSGTYPE"] == SUB].itertuples(index=False):
        first_sub.setdefault(r.PLAYER1_ID, "out")
        first_sub.setdefault(r.PLAYER2_ID, "in")
        team[r.PLAYER1_ID], team[r.PLAYER2_ID] = r.PLAYER1_TEAM_ID, r.PLAYER2_TEAM_ID
    starters = {pid: team[pid] for pid, s in first_sub.items() if s == "out"}
    for r in ev[(ev["EVENTMSGTYPE"] != SUB) & ~ev["bench_event"]].itertuples(index=False):
        for pid, tid in ((r.PLAYER1_ID, r.PLAYER1_TEAM_ID), (r.PLAYER2_ID, r.PLAYER2_TEAM_ID),
                         (r.PLAYER3_ID, r.PLAYER3_TEAM_ID)):
            if pd.notna(tid) and pid and pid not in first_sub:
                starters.setdefault(pid, tid)
    return starters


def game_stints(game):
    """All stints of one game. Returns (list of stint dicts, number of dropped periods)."""
    home = game["PLAYER1_TEAM_ID"][game["HOMEDESCRIPTION"].notna()].mode()[0]
    away = game["PLAYER1_TEAM_ID"][game["VISITORDESCRIPTION"].notna()].mode()[0]
    stints, dropped = [], 0
    prev_away, prev_home = 0, 0                      # running score ("away - home")

    for period, ev in game.groupby("PERIOD", sort=True):
        starters = period_starters(ev)
        on = {home: {p for p, t in starters.items() if t == home},
              away: {p for p, t in starters.items() if t == away}}
        valid = len(on[home]) == 5 and len(on[away]) == 5

        cur = None
        offense = None

        def new_stint():
            return {"game_id": game.name, "period": period,
                    "home_ids": tuple(sorted(on[home])), "away_ids": tuple(sorted(on[away])),
                    "home_pts": 0, "away_pts": 0, "home_poss": 0, "away_poss": 0}

        if valid:
            cur = new_stint()
        for r in ev.itertuples(index=False):
            # Score always tracked (even in dropped periods) so later deltas stay correct
            if isinstance(r.SCORE, str):
                a, h = (int(x) for x in r.SCORE.split(" - "))
                if valid:
                    cur["away_pts"] += a - prev_away
                    cur["home_pts"] += h - prev_home
                prev_away, prev_home = a, h
            if not valid:
                continue

            if r.EVENTMSGTYPE == SUB:
                team = r.PLAYER1_TEAM_ID
                if r.PLAYER1_ID not in on[team] or r.PLAYER2_ID in on[team]:
                    valid = False                    # lineup inconsistent -> drop rest of period
                    stints.append(cur)
                    continue
                stints.append(cur)
                on[team] = (on[team] - {r.PLAYER1_ID}) | {r.PLAYER2_ID}
                cur = new_stint()
                continue

            if r.EVENTMSGTYPE in (SHOT_MADE, SHOT_MISS, FT, REB, TOV) and not r.tech_ft:
                if r.team1 in (home, away) and r.team1 != offense:
                    offense = r.team1
                    cur["home_poss" if offense == home else "away_poss"] += 1

        if cur is not None and valid:
            stints.append(cur)
        if not (len(starters) and sum(1 for t in starters.values() if t == home) == 5
                and sum(1 for t in starters.values() if t == away) == 5) or not valid:
            dropped += 1
    return stints, dropped


def season_stints(year):
    df = prepare_events(pd.read_parquet(RAW_DIR / f"pbp_{season_label(year)}.parquet"))
    all_stints, dropped, periods = [], 0, 0
    for gid, game in df.groupby("GAME_ID", sort=False):
        game.name = gid
        s, d = game_stints(game)
        all_stints += s
        dropped += d
        periods += game["PERIOD"].nunique()
    st = pd.DataFrame(all_stints)
    st["season"] = season_label(year)
    print(f"{season_label(year)}: {len(st)} stints, dropped {dropped}/{periods} periods "
          f"({dropped / periods:.2%})")
    return st


#%%
STINTS_PATH = Path("../data/processed/stints.parquet")
stints = pd.concat([season_stints(y) for y in range(FIRST_SEASON, LAST_SEASON + 1)], ignore_index=True)
stints.to_parquet(STINTS_PATH, index=False)


#%%
# ---------------- RIDGE (one lambda for all seasons) ----------------
# Row = stint. y = home margin per 100 possessions, weight = possessions.
# X: +1 for the 5 home players, -1 for the 5 away players; the intercept (unpenalised) is home court.
# Penalty lambda * ||beta||^2 shrinks every player toward 0 (league average).
# With possession weights, a player with P possessions has X'WX diagonal ~ P, so (orthogonal-design
# approximation) his estimate is shrunk by P / (P + lambda): k in the state-space model equals lambda.
from scipy import sparse
from sklearn.linear_model import Ridge

stints = pd.read_parquet(STINTS_PATH)


def season_design(st):
    st = st[(st["home_poss"] + st["away_poss"]) > 0]
    poss = (st["home_poss"] + st["away_poss"]).to_numpy() / 2
    y = 100 * (st["home_pts"] - st["away_pts"]).to_numpy() / poss
    home = np.stack(st["home_ids"].to_numpy())
    away = np.stack(st["away_ids"].to_numpy())
    players = np.unique(np.concatenate([home.ravel(), away.ravel()]))
    col = {p: j for j, p in enumerate(players)}
    n = len(st)
    rows = np.repeat(np.arange(n), 10)
    cols = np.array([col[p] for p in np.hstack([home, away]).ravel()])
    vals = np.tile(np.r_[np.ones(5), -np.ones(5)], n)
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(n, len(players)))
    return X, y, poss, players, st["game_id"].to_numpy()


def fit_ridge(X, y, w, lam):
    return Ridge(alpha=lam, fit_intercept=True, solver="sparse_cg", tol=1e-6).fit(X, y, sample_weight=w)


designs = {s: season_design(g) for s, g in stints.groupby("season")}


#%%
# Lambda by 5-fold CV, folds by game, error pooled across all seasons (possession-weighted MSE)
LAMBDAS = [250, 500, 1000, 2000, 4000, 8000, 16000]
rng = np.random.default_rng(0)
cv_rows = []
for season, (X, y, w, players, games) in designs.items():
    ug = np.unique(games)
    fold_of_game = dict(zip(ug, rng.integers(0, 5, len(ug))))
    fold = np.array([fold_of_game[g] for g in games])
    for lam in LAMBDAS:
        for f in range(5):
            tr, te = fold != f, fold == f
            m = fit_ridge(X[tr], y[tr], w[tr], lam)
            err = ((y[te] - m.predict(X[te])) ** 2 * w[te]).sum()
            cv_rows.append({"season": season, "lam": lam, "sse": err, "w": w[te].sum()})
cv = pd.DataFrame(cv_rows)
pooled = cv.groupby("lam").apply(lambda g: g["sse"].sum() / g["w"].sum())
print("Possession-weighted CV MSE by lambda (pooled over seasons):")
print(pooled.round(2))
print(cv.groupby(["season", "lam"]).apply(lambda g: g["sse"].sum() / g["w"].sum())
        .unstack().round(1))
LAMBDA = int(pooled.idxmin())
print("Chosen lambda:", LAMBDA)


#%%
# ---------------- PLAYER-SEASON PANEL ----------------
pbp_names = []
for y in range(FIRST_SEASON, LAST_SEASON + 1):
    p = pd.read_parquet(RAW_DIR / f"pbp_{season_label(y)}.parquet", columns=["PLAYER1_ID", "PLAYER1_NAME"])
    pbp_names.append(p.dropna())
names = pd.concat(pbp_names).drop_duplicates("PLAYER1_ID").set_index("PLAYER1_ID")["PLAYER1_NAME"]

panel = []
for season, (X, y, w, players, games) in designs.items():
    m = fit_ridge(X, y, w, LAMBDA)
    player_poss = np.asarray(abs(X).T @ w).ravel()          # possessions on the floor
    panel.append(pd.DataFrame({"season": season, "player_id": players.astype(int),
                               "rapm": m.coef_, "possessions": player_poss,
                               "home_court": m.intercept_}))
panel = pd.concat(panel, ignore_index=True)
panel["player"] = panel["player_id"].map(names)
print(panel.groupby("season")["home_court"].first().round(2))


#%%
# ---------------- AGE AND DRAFT (joined by player id) ----------------
import json
import time
from nba_api.stats.endpoints import leaguedashplayerbiostats

BIO_DIR = Path("../data/raw/bio")
BIO_DIR.mkdir(parents=True, exist_ok=True)
bios = []
for y in range(FIRST_SEASON, LAST_SEASON + 1):
    s = season_label(y)
    path = BIO_DIR / f"bio_{s}.parquet"
    if not path.exists():
        b = leaguedashplayerbiostats.LeagueDashPlayerBioStats(season=s, timeout=60).get_data_frames()[0]
        b.to_parquet(path, index=False)
        time.sleep(1)
    b = pd.read_parquet(path)[["PLAYER_ID", "AGE", "DRAFT_YEAR", "DRAFT_NUMBER"]]
    bios.append(b.assign(season=s))
bio = pd.concat(bios).rename(columns={"PLAYER_ID": "player_id", "AGE": "age",
                                      "DRAFT_YEAR": "draft_year", "DRAFT_NUMBER": "draft_position"})

out = panel.drop(columns="home_court").merge(bio, on=["season", "player_id"], how="left")
print("Player-seasons without bio data:", out["age"].isna().sum(), "of", len(out))
out.to_csv("../data/processed/own_rapm_entries.csv", index=False)
(Path("../data/processed/own_rapm_meta.json")
 .write_text(json.dumps({"lambda": LAMBDA, "note": "k in the state-space measurement equation = lambda"}, indent=2)))
