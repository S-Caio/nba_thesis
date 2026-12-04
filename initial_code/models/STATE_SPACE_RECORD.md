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
