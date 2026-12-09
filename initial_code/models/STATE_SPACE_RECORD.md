# State-space talent model: record of decisions, results and limitations

Last updated: 2026-12-02. Code: `initial_code/models/state_space_rating.py` (sections 1–8).
Data: `initial_code/data/processed/own_rapm_entries.csv`, built by `initial_code/processing/build_own_rapm.py`.
Full run: `sbatch` job running `python -u state_space_rating.py` from `initial_code/models/` (partition `all`,
4 CPUs, 16 GB). It takes about 6 minutes. The reference run is SLURM job 22135145, completed 2026-12-02, exit 0,
log `initial_code/results/state_space_full_run_22135145.log`. All numbers below match that log, except where
marked.

## 1. Purpose

The simulation studies how **draft mechanics affect tanking**. It needs four things from a player-rating model:

1. rookie talent, especially the right tail (what a top pick is worth);
2. how fast young players develop;
3. how long talent persists;
4. a realistic spread of talent.

The previous model, OLS `rapm_next ~ rapm_lag + age + age² + draft + draft²` on DARKO WOWY RAPM
(`models/next_season_rapm.py`, used by `evolve_v5` in `free_agency/utils.py`), compressed the talent
distribution: great players were under-predicted and bad players over-predicted. This work replaces it with a
latent-talent (state-space) model on our own single-season RAPM.

## 2. Data decisions

### 2.1 DARKO WOWY RAPM dropped
- DARKO's own description (darko.app/wowy, Dec 2026): "a retrospective, smoothed rating: each game's value can
  use the player's games both before and after that date". So it is not a single-season measurement, and it
  leaks future information.
- Empirical check: seasons with fewer than 150 possessions still correlate **0.62** with the previous season.
  Plain shrinkage toward a constant cannot produce that.
- Consequence: persistence is built into the data, so the year-to-year dynamics (and the old OLS model's CV
  results) are biased and too optimistic.

### 2.2 Alternatives rejected
- **DARKO DPM.** It is a forecast (a belief), built with a Kalman filter, an aging curve and a rookie prior from
  draft slot. Using it would mean filtering a filter. Its spread is a shrunk belief, not talent. Its draft prior
  is circular for a draft thesis. Historical values are not downloadable.
- **nbarapm.com 1-year RAPM.** Available only through an undocumented per-player endpoint (`/scposs`), with no
  license or terms. The user decided against scraping or emailing.
- **2-year RAPM.** Overlapping windows give correlated noise, the same problem as DARKO.

### 2.3 Own single-season RAPM (`processing/build_own_rapm.py`)
- Source: stats.nba.com play-by-play mirrored at github.com/shufinskiy/nba_data, 2006-07 to 2017-18.
  Regular season only. Net RAPM only. Keyed by NBA player_id.
- Lineups: a substitution-based starter rule. Event numbers are not chronological, so a player is a starter if
  his first substitution in the period is being subbed OUT. 5v5 resolved in **99.7–99.8%** of periods
  (the naive rule managed 96.3%). The rest (0.18–0.30% per season) are dropped. **Heuristic.**
- Possessions: a new possession whenever the team with the ball changes (shots, FTs, turnovers, rebounds;
  technical FTs ignored). Home and away possessions agree within 0.8 per game on average; about 93 per team
  per game (official 2010-11 pace about 92). **Heuristic.**
- Ridge regression on stints: y = home margin per 100 possessions, weighted by possessions, +1/−1 player
  indicators, unpenalised home-court intercept, prior 0.
  **λ = 2000 for all seasons**, chosen by game-fold CV pooled across seasons; it was best or tied in almost every
  season. Home court comes out at 2.0–3.6 points per 100 possessions and falls over time.
- Validation:
  - seasons with fewer than 150 possessions now correlate **0.00** with the previous season (DARKO: 0.62);
  - the correlation rises to 0.44 above 2,500 possessions;
  - correlation with DARKO is 0.67;
  - the 2015-16 top 10 is face-valid (Draymond Green, LeBron James, Curry, Leonard, Durant, …);
  - age and draft from `leaguedashplayerbiostats` matched all 5,670 player-seasons.
- Year-to-year correlation for regular players is only about 0.44. Single-season RAPM is noisy, and that noise
  is what the state-space model is for.

## 3. The model

    Transition:  theta_{t+1} = c + rho*theta_t + b1(age-27) + b2(age-27)^2 + w,  w ~ N(0, tau2)
                 (applied once per season, including seasons a player misses)
    Measurement: RAPM_t = s*theta_t + s*u,  s = poss/(poss+k),  u ~ N(0, sigma2/poss)
    Entry:       rookies theta ~ N(a0 + a1(age-22), Pr)      [age only]
                 players already in the league in 2006-07: theta ~ N(mv, Pv)

Estimated by MLE: a hand-written scalar Kalman filter vectorised over players, scipy L-BFGS-B followed by
Nelder-Mead, standard errors from a numerical Hessian.

Design decisions and reasons:
- **ρ estimated, not fixed at 1.** The random walk becomes a test, not an assumption.
- **No player random effect, no "potential", no lognormal scale.** The panel is short (median 3 seasons) and the
  user prefers simplicity. The user's earlier hand-tuned lognormal model with potential is structurally the same
  model with κ = 1 − ρ, plus potential and a log scale. A fat lognormal tail would mechanically inflate the value
  of top picks, so its size must come from data.
- **Ridge-aware measurement.** RAPM is shrunk by s = poss/(poss+k). Under an orthogonal-design approximation
  k = λ. **Approximation:** players are treated as shrunk one at a time, although ridge shrinks teammates jointly.
- **Rookie prior uses age only.** In the simulation, draft pick is an outcome of a scouting signal, so talent
  cannot be conditioned on it.
- **Rookie flag.** Drafted players are rookies if draft_year ≥ 2006. Undrafted players are rookies if first seen
  after 2006-07. **Heuristic:** 50 undrafted "rookies" are 27 or older at entry, possibly returnees.

## 4. Main results (5,670 player-seasons, 1,332 players)

| Parameter | Estimate (SE) | Reading |
|---|---|---|
| ρ | 0.916 (0.020) | random walk rejected: LR = 24.4, p < 1e-6 |
| τ² | 1.21 (talent shock SD ≈ 1.1 per season) | |
| k | 1,632 (95% CI about 1,480–1,800) | close to λ = 2000; the approximation roughly holds |
| σ² | 20,300 (about 2.3× the orthogonal value of ~8,800) | teammate collinearity |
| rookie mean a0 / SD | −1.41 at age 22 / 1.95 | |
| age curve | peak at 26–27; a 19-year-old entrant gains about 3 points by 25 | |
| veteran entry mean / SD | 0.11 / 2.38 | |

- Log-likelihood −11135.1.
- Parameter recovery on synthetic data built on the real panel structure (5 reps): every parameter within
  about 1–2 SD of its true value.

### Calibration (section 6; figures in `initial_code/results/state_space_calibration/`)

| | In-sample one-step | Out-of-sample (expanding window) |
|---|---|---|
| var(z) (ideal 1) | 0.994 | 1.014 |
| mean z | −0.076 | −0.057 |
| coverage 50/80/90/95% | 49/81/90/95% | 49/81/90/95% |
| KS test on PIT | p < 0.001 | p = 0.03 |
| log score | −1.964 | −2.009 |

- Intervals are well calibrated. Forecasts are slightly optimistic overall (about 0.07 SD).
- By minutes they are opposite: too optimistic for light-minute players (mean z −0.38 below 500 possessions),
  too pessimistic for heavy-minute players (+0.21 above 3,000). See §6.
- Shape (test statistics): observed RAPM skewness is 0.39 and the 99th percentile 5.78. One-step replicates give
  0.15 and 5.38; generative replicates give 0.01 and 4.98. Most of this gap is explained by minutes (§6).

## 5. Comparison with alternatives (section 8)

**One-season out-of-sample forecasts** (3,445 test pairs; all models get next season's possessions where they use
them):

| Model | RMSE | Log score | 90% coverage |
|---|---|---|---|
| OLS lag1+age | 1.978 | −2.102 | 0.898 |
| OLS lag1+age+draft | 1.965 | −2.095 | 0.900 |
| OLS spline(lag)+spline(age) | 1.956 | −2.090 | 0.894 |
| OLS lag1+lag2+age+poss | **1.883** | −2.052 | 0.901 |
| OLS spline+lag2+poss | 1.891 | −2.057 | 0.900 |
| State-space | 1.889 | **−2.009** | 0.899 |
| State-space, age spline | 1.892 | −2.010 | 0.900 |

**Three seasons ahead (the attenuation check).** Each model is iterated with noise, the way the environment uses
it. 2,564 player-seasons; in-sample parameters; positive bias = model too pessimistic.

| Model | RMSE | Bias, top 10% at t | Bias, bottom 10% at t | 99th pct of draws (actual 6.27) |
|---|---|---|---|---|
| OLS lag1+age | 2.162 | **+1.67** | −0.50 | 5.15 |
| OLS spline+spline | 2.147 | **+1.47** | −0.59 | 5.35 |
| State-space | **1.987** | +0.33 | +0.07 | 5.67 |
| State-space, possessions from season t only* | 2.014 | +0.20 | +0.23 | 5.73 |
| State-space, age spline | 1.991 | +0.32 | +0.08 | 5.66 |

\* A one-off fairness check, not part of the script: the target season's possessions (which OLS doesn't get) were
replaced by season t's possessions. The conclusion is unchanged.

Conclusions:
- On one-season forecasts, the state-space model ties the best OLS on RMSE and has the best log score.
- **It removes most of the multi-season attenuation** that motivated the work. Splines do not fix attenuation
  in OLS.
- **Age spline vs quadratic:** log-likelihood −11132.6 vs −11135.1; AIC 22295.1 vs 22294.2. Identical on every
  check, so the **quadratic is kept**. The spline option stays in the code (`SPLINE_MODEL_NAMES`, `age_drift`).

### 5b. Best OLS vs state-space, head to head (section 9; figures in `results/state_space_calibration/ols_vs_state_space/`)

The best OLS is `OLS lag1+lag2+age+poss`. Unlike the iterable OLS in §5, it is given each future season's
**actual possessions**.
- *Career continuation:* both models start from a player's first observed season (951 players, 4,009 simulated
  seasons).
- *Three seasons ahead:* 2,411 starts with seasons t..t+3 all observed.

| | State-space | Best OLS |
|---|---|---|
| One-step RMSE / log score | 1.889 / **−2.009** | **1.883** / −2.052 |
| One-step KS p (PIT uniform) | 0.03 | **0.81** |
| One-step bias, < 500 poss / > 3,000 poss | −0.44 / +0.39 | +0.37 / +0.23 |
| Continuation RMSE / SD ratio | 2.093 / **0.998** | **2.025** / 0.971 |
| Continuation p99 (observed 6.18) | **5.30** | 5.03 |
| 3-ahead RMSE | 2.030 | **2.008** |
| 3-ahead bias, top 10% / bottom 10% | **+0.32 / +0.06** | +0.79 / −0.22 |
| 3-ahead decile 10 mean (observed 2.08) | **1.76** | 1.29 |

- The OLS wins on point accuracy because it uses future possessions as evidence of talent, which the
  state-space model ignores (§6).
- The state-space model wins on attenuation, spread and predictive density.
- **Neither reproduces the skew** (observed 0.38; both models' replicates about 0.05–0.09).
- In the environment the possessions OLS cannot be used as is: it would need minutes as a predictor, so agents'
  minutes choices would drive ratings (the causal loop in §6). Without possessions, the OLS attenuation is much
  worse (top-10% bias +1.5 to +1.7, §5).

## 6. The minutes limitation (main known weakness)

**What it is.** Talent evolves independently of playing time. Possessions only set how noisy a season's RAPM is;
they are not used as evidence of talent. Coaches give minutes to players they believe are good, so minutes carry
information the model ignores.

**Evidence.** Standardised forecast errors rise with possessions: −0.37 SD below 300 possessions, +0.39 SD above
4,500.

**Selection check (section 5).** Synthetic data: talent simulated from the fitted model; within each real
team-season, the team's actual possession totals are handed out by rank of perceived talent
θ + N(0, η²) (an assumption of the check only).
- η ≈ 2 reproduces the high-minutes end (+0.38 vs +0.39) but only half the low end (−0.17 vs −0.37).
- At η = 2 (4 reps) the naive fit biases the rookie mean up by about 0.7 (−0.71 vs −1.41), the rookie variance
  down by about 10% (3.44 vs 3.82) and τ² down by about 20% (0.96 vs 1.21); ρ, k and σ² are essentially
  unbiased. The fuller correction below moves τ² by only about 7%, so treat the 20% as a rough upper figure.

**Bias correction (section 8a).** Iterated simulation correction, converged to within 0.08 of the target:

| | Naive | Corrected η=1 | **η=2** | η=3 |
|---|---|---|---|---|
| ρ | 0.916 | 0.946 | 0.938 | 0.931 |
| τ² | 1.21 | 1.35 | 1.29 | 1.31 |
| rookie mean a0 | −1.41 | −2.53 | **−2.18** | −1.96 |
| rookie variance Pr | 3.82 | 6.10 | **4.87** | 4.60 |
| veteran mean mv | 0.11 | −0.85 | −0.55 | −0.36 |

The direction is robust: rookies are worse on average but more spread out, so there are more true stars per
draft class. The size depends on η. Use it as a **robustness check**: compare tanking results under the naive
and corrected rookie distributions.

**Skew explained.** Symmetric Gaussian talent plus minutes-follow-talent gives skewness 0.24 and matches
p05/p95 (−3.05 / 3.66 vs observed −3.23 / 3.64). Without selection the skewness is 0.01. So most of the
"thin right tail" is a measurement effect: stars play a lot and are shrunk less; bad players are pulled
toward 0.

**In the simulation environment.** Agents choose a minutes blend w·BEST + (1−w)·WORST (constants.py). Talent
does not depend on minutes, so agents' minutes choices do not shape development. This is an explicit assumption:
**no causal effect of playing time on development**. Estimating such an effect from these data would mostly
capture selection, would extrapolate to w = 0 (worst players at 38 minutes), and would create a loop agents
could exploit. If the effect matters to the argument, add it as a hand-set **scenario parameter** with a
sensitivity check, not an estimated one.

## 7. Approaches tried and rejected (with numbers)

| Approach | Result | Why rejected |
|---|---|---|
| Draft pick in the rookie prior, to calibrate scouting noise σ_scout | the pick explains **0.6%** of rookie talent variance; implied σ_scout SD 24.5 | Top picks are not better as rookies (year 0: picks 1–3 average −0.59 vs −0.43 for picks 31–60) but are by year 4 (+1.51 vs +0.41) and enter younger (20.6 vs 22.9). Pick value runs through age and development. **Parked** until the simulation wiring. |
| Two-component mixture for entry talent (rookies and veterans) | +2.9 log-likelihood for 6 parameters; AIC 22300 vs 22294; parameters differ wildly across 5 starting points | Not identified; the skew is explained by minutes. Code removed. |
| Minutes as a second linear measurement, log MPG = α + β·θ + e | rookie variance 3.8 → 15.9, τ² doubled, RAPM down-weighted | MPG vs talent is a hockey stick (about 15 MPG for all below-average players, rising and capping at about 34–38 MPG above), so a linear link redefines talent as playing time. Code removed. |
| Potential / lognormal scale (the user's hand-tuned model) | not fitted | The user chose simplicity. A fat tail would need an approximate filter, and its size drives the tanking results. |
| Age spline (5 df) in the transition | AIC 22295.1 vs 22294.2 | No gain; the quadratic is kept. The code stays as a benchmark. |

## 8. Assumptions and weaknesses (summary)

1. **Minutes ignored as evidence of talent** (§6). Biases the rookie prior (mean too high, variance too low) and
   the measured shape. A bias-corrected alternative exists; it depends on an assumed minutes rule.
2. **Orthogonal-design ridge approximation** in the measurement (k = 1,632 vs λ = 2000; σ² 2.3× the
   theoretical value).
3. **Gaussian talent, entry and shocks.** Supported against a mixture, but a small unexplained gap remains at
   the very top (generative p99 5.35 with selection vs 5.78 observed).
4. **Rookie flag heuristic** (undrafted returnees), and **left-censoring**: 2006-07 incumbents get a separate
   veteran prior.
5. **Own-RAPM heuristics**: period starters (0.2–0.3% of periods dropped) and possession counting. Traded
   players are assigned to their main team in the selection check.
6. **Survivorship**: the rookie prior describes players who reach the NBA and play, not all draftees.
7. **No player random effect.** Persistence comes only from ρ.
8. **Draft value** is not yet modelled (parked). In the data it works through age and development.
9. **No injuries** modelled.
10. The 3-seasons-ahead and generative checks use in-sample parameters: they diagnose compression, not
    forecast skill.

## 9. Not yet done / next steps

- Wire the model into the environment: replace `evolve_v5` and the rookie RAPM KDE (`free_agency/utils.py`,
  `state.py`, `player_lifecycle.py`). Rookies come from the age-only prior; the initial league from the veteran
  distribution; wins use θ; teams observe θ + N(0, σ_obs²) with constant noise (σ_obs not yet chosen).
- Decide how drafting works: a scouting signal on projected development (age-correlated), not on entry talent.
- Tanking sensitivity: naive vs bias-corrected rookie distributions; optionally a hand-set minutes→development
  scenario.
- `models/next_season_rapm.py` and the DARKO-based `lagged_ratings.csv` are now superseded; their CV numbers
  were flattered by DARKO's smoothing.

## 10. Box-score ratings as a second measurement (2026-12-09)

Data: Basketball-Reference advanced stats 2006-07 to 2017-18 (`data/raw/bball_ref_advanced/`), merged by
`processing/build_box_table.py` into `data/processed/own_rapm_box_entries.csv` (5,666 / 5,670 player-seasons
matched; traded players use the season-total row). **Heuristic (user-approved):** box-score values below 50
possessions are treated as missing (not Gaussian there: BPM kurtosis 77, WS/48 18.7). Results barely move at
cutoffs 0 and 150.

RAPM stays the anchor of θ in every variant, so θ and the rookie prior are in RAPM points throughout:

    RAPM_t = s·θ_t + s·u_t
    BOX_t  = m + g·θ_t + b_i + e_t,   e_t ~ N(0, ω/poss),   b_i ~ N(0, φ²) constant per player,   corr(u, e) = r

The **persistent gap b_i** is essential. Without it (BPM, first fit), θ absorbed the box score's player-type bias:
RAPM one-step errors became autocorrelated within player (0.087, about 6 SE, vs 0.012), and intervals were too
narrow. With b_i the autocorrelation is about 0. A correct filter has serially uncorrelated innovations, so this
is the key specification check. A constant noise floor ω0 was dropped (LR 1.9).

**r (within-season error correlation)** is peaked in the likelihood and recovered well on synthetic data, but
on real data any r ≥ 0.1–0.2 brings back the RAPM error autocorrelation and shifts ρ, τ², σ² and k. Rule
(user-approved): r is freed only if it is peaked, recovered and leaves the autocorrelations below 0.03. It fails
the last condition for both BPM and WS, so **r = 0**, with r = 0.3 shown as a sensitivity.

| (r = 0) | RAPM only | + BPM | + WS/48 |
|---|---|---|---|
| ρ / τ² | 0.916 / 1.21 | 0.897 / 1.55 | 0.842 / 2.04 |
| σ² / k | 20,300 / 1,632 | 19,550 / 1,630 | 18,360 / 1,563 |
| φ² (box-score units) | – | 1.08 | 7.02 (≈ 1.46 RAPM pts after dividing by g) |
| OOS one-step RAPM RMSE / log score | 1.873 / −1.994 | **1.837 / −1.975** | 1.864 / −1.989 |
| OOS PIT KS p | 0.008 | 0.68 | 0.93 |
| median filtered SD, 1st / 3rd season | 1.82 / 1.52 | 1.32 / 1.10 | 1.48 / 1.22 |
| 3-ahead RMSE / bias top decile | 1.987 / +0.32 | 1.976 / +0.42 | 2.052 / +0.69 (best OLS +0.79) |
| rookie a0 / Pr (age 22) | −1.41 / 3.82 | −2.04 / 3.43 | −1.83 / 4.23 |
| rookie p99 at age 20 | 2.80 | 2.14 | 2.73 |
| selection check η=2: bias a0 / Pr | +0.68 / −0.32 (BPM run) | +0.45 / −0.49 | +0.60 / −0.74 (RAPM only: +0.79 / −0.55) |

Reading:
- **BPM** forecasts RAPM best and cuts uncertainty most. It lowers the rookie mean by 0.6 and shrinks the
  rookie right tail (p99 at age 20: 2.80 → 2.14).
- **WS/48** helps less out of sample. It lowers the rookie mean by 0.3–0.4 and slightly widens the prior, so
  the tail is about unchanged. But **it brings back much of the 3-seasons-ahead attenuation for stars** (top
  decile +0.69, close to OLS). This is driven by lower persistence (ρ 0.84, τ² 2.0).
  **Hypothesis, untested:** WS/48 has a team component (DWS from team defence, credit tied to team wins). It is
  semi-persistent: it lasts while a player stays with a team and resets on a trade. It is neither i.i.d. noise
  nor a constant b_i, so the model reads it as talent shocks that decay.
- Neither box score fixes the minutes-selection bias. Both reduce the rookie-mean bias somewhat; neither fixes
  the variance.
- Figures: `results/state_space_calibration/ws48/` (attenuation in RAPM and WS units, rookie prior).
  Logs: `results/state_space_bpm_run_22384516.log`, `results/state_space_ws_run_22386285.log`.
  The script now contains the WS variant. The BPM variant was the same code with BPM in place of WS (and ω0,
  later dropped).
- The exports (2b) still come from the RAPM-only model. Which model to adopt is an open decision.

### 10b. All three measurements and the external game test (section 11, SLURM 22388358)

RAPM + BPM + WS/48: each box score has its own persistent gap. The two gaps are correlated (rb = 0.53) and so
are the season errors (q = 0.80, i.e. they share the box score). This was user-approved. Without these
correlations the box score would be counted twice. A general batched filter (`kalman3`) reproduces the RAPM+WS
model exactly and matches a dense filter. Recovery is within about 1.4 SE.

| | RAPM only | +BPM | +WS | +BPM+WS |
|---|---|---|---|---|
| ρ / τ² | 0.916 / 1.21 | 0.897 / 1.55 | 0.842 / 2.04 | 0.902 / 1.48 |
| OOS one-step RAPM RMSE | 1.873 | **1.837** | 1.864 | 1.842 |
| **Games (10,829, unseen seasons): corr / slope** | 0.381 / 0.93 | **0.397** / 0.85 | 0.385 / 0.83 | 0.396 / 0.84 |
| **Team-seasons (270): R² / slope** | 0.620 / 1.00 | **0.667** / 0.91 | 0.619 / 0.87 | 0.659 / 0.90 |
| Stars, mean RAPM at t+4 (observed 2.22) | 1.50 | 1.29 | 0.99 | 1.32 |
| Stars, θ forecast from t vs later estimate, gap at t+4 | 0.60 | 0.84 | 1.09 | 0.82 |
| rookie a0 / Pr; p99 at age 20 | −1.41 / 3.82; 2.80 | −2.04 / 3.43; 2.14 | −1.83 / 4.23; 2.73 | −2.05 / 3.37; 2.09 |

**Game test (11f).** A game's predicted margin is the sum of each lineup's θ belief entering the season (data
and parameters up to the previous season), weighted by stint possessions. Benchmark: last season's raw RAPM
(games corr 0.343, team R² 0.53).
- BPM adds real information about winning: team-season R² goes from 0.62 to 0.67.
- **WS/48 adds nothing**, alone or on top of BPM. A WS-informed θ is not a better measure of winning impact.
- The slope is ≈ 1 only for RAPM-only. The box-score models' θ spreads teams about 10–15% too far apart.

**Stars in θ units (`ws48/8_star_trajectory_theta.png`).** In every model the θ forecast from season t falls
below the model's own later θ estimates. Under a correct model they would agree on average, so this is a
misspecification signal in θ itself. It is largest with WS. The WS model's good attenuation in WS units comes
from b_i carrying the stars' persistence, not from θ.
**Hypothesis:** a single ρ is too little persistence for stars. Some players' talent is more stable than the
common AR(1) allows, which points toward heterogeneity in level or persistence (the player random effect
rejected in §3).

**Test statistics (`ws48/6_test_statistics_all.png`).** No model reproduces the skew or p99 in career
continuation. BPM slightly improves the one-step skew and p99.

## 11. Player random effect μ_i (section 12, SLURM 22391761, 2026-12-09)
Model: θ_{t+1} = c + ρθ_t + (1−ρ)μ_i + drift(age) + w, with μ_i ~ N(0, σ_μ²). At entry θ_0 = prior + μ_i + x_0.
One new parameter. The filter is still the exact linear Kalman filter, with state (θ, μ, b_BPM). Checks: with
σ_μ² = 0 it reproduces the earlier log-likelihoods, and it matches a dense 4-D filter. Figures are in
`results/state_space_calibration/random_effect/`.

| | RAPM only | RAPM only + RE | RAPM+BPM | RAPM+BPM + RE |
|---|---|---|---|---|
| loglik | −11135.1 | −11132.5 | −22442.2 | −22434.1 |
| LR vs σ_μ²=0 (50:50 mixture p) | | 5.26 (0.011) | | 16.08 (3e-5) |
| σ_μ² | 0 | 2.39 | 0 | 2.30 |
| ρ | 0.916 | 0.838 | 0.897 | 0.835 |
| τ² | 1.21 | 1.35 | 1.55 | 1.57 |
| Pr (non-permanent entry variance) | 3.82 | 1.20 | 3.43 | 1.24 |
| OOS RAPM RMSE / KS p | 1.873 / 0.008 | 1.871 / 0.001 | 1.837 / 0.68 | 1.830 / 0.72 |
| Game test: team-season R² / slope | 0.620 / 1.00 | 0.619 / 1.01 | 0.667 / 0.91 | 0.671 / 0.93 |
| Stars: θ estimate − forecast at t+4 | 0.60 | 0.60 | 0.84 | 0.80 |
| Stars: simulated RAPM at t+4 (obs 2.22) | 1.52 | 1.51 | 1.28 | 1.35 |

- **Identified, but weakly.** The profile peaks near σ_μ² = 2 and collapses at 4, where Pr hits 0. Recovery of
  log σ_μ² is −1.4 SE (3 reps), with a large spread across reps. μ mainly re-splits the entry variance:
  Pr + σ_μ² stays about 3.5–3.8. Most of the variance at entry is now "permanent", and ρ drops to compensate.
- **It does not fix star persistence.** The θ forecast-vs-estimate gap and the simulated star RAPM path are
  essentially unchanged. A faster reversion (lower ρ) toward a shrunk μ̂ gives the same forecast as a slower
  reversion toward the common mean.
- **Step 0 (lag correlations of RAPM, at least 1,500 possessions):** observed 0.42, 0.35, 0.34, 0.31, 0.27.
  Every model overpredicts lags 1–2 (0.46–0.50) and matches lags 4–5. The RE barely changes the profile.
  This is indicative only, because long lags exist only for survivors.
- **Everything else is neutral:** innovation autocorrelation at lags 1–3, 3-ahead attenuation, the game test
  (+0.004 R²), and the rookie projection at age 25 (the RE lowers the mean slightly and widens the SD slightly).
- **Leading alternative explanation for the star gap (not tested):** survivorship. The star panel (`starts4`)
  keeps only players observed at t through t+4, and staying in the rotation depends on recent performance.
  Survivors are therefore those with positive θ shocks, so their later estimates exceed any unconditional
  forecast. The out-of-sample mean z of +0.3 at 4,500+ possessions in every model is the same signature. This
  is the minutes-selection issue of §6, not a missing persistence term.

Decision pending (user): the RE is statistically significant but changes no substantive output.
