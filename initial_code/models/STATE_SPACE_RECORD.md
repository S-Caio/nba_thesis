# State-space talent model: record of decisions, results and limitations

Last updated: 2026-12-11 (decision log: §13; roll-forward check: §14; ADOPTED MODEL: §15; team-win calibration: §16; session log: §17). Code: `initial_code/models/state_space_re.py` (adopted model and exports), `initial_code/models/state_space_rating.py` (RAPM-only benchmarks and checks, exports switched off), `initial_code/models/sim_cohort_tube.py` (§14; BROKEN since the 2-D talent_model, see ENV_RECORD §11), `initial_code/models/team_win_calibration.py` (§16).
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

### 5c. Lag regression with a player random intercept (one-off benchmark, SLURM 22396946, 2026-12-09)
**Question.** Does a player-level random effect fix the attenuation of a lag model? Model:
RAPM_{t+1} = b0 + b1·RAPM_t + age + age² + u_i + e, with u_i ~ N(0, σ_u²) (statsmodels MixedLM, REML). Same pairs as
section 4 and the same 3-ahead set as section 8; the OLS rows reproduce §5 exactly. The player effect for a forecast
made at t uses only pairs whose next season is ≤ t: û_i = n·σ_u²/(n·σ_u² + σ_e²) × mean residual (0 with no
history). The script was a temporary one-off and is deleted; the output is in `results/re_lags_run_22396946.log`.

- Fit: the lag coefficient falls from 0.40 (OLS) to **0.19**; σ_u² = 0.84, σ_e² = 3.21 (the player effect is 21%
  of the residual variance).

| Model | One-step OOS RMSE / log score | 3-ahead RMSE | 3-ahead bias, top / bottom 10% | 3-ahead 90% coverage | p99 draws (actual 6.27) |
|---|---|---|---|---|---|
| OLS lag1+age | 1.978 / −2.102 | 2.162 | +1.67 / −0.50 | 0.90 | 5.15 |
| OLS lag1+lag2+age | 1.937 / −2.081 | | | | |
| RE, û_i from data up to t | 1.934 / −2.081 | 2.067 | **+0.81** / −0.10 | 0.85 | 4.80 |
| RE, u_i unknown (drawn; new player) | | 2.227 | +2.13 / −0.58 | 0.89 | 5.00 |
| State-space (§5) | **1.889 / −2.009** | **1.987** | **+0.33** / +0.07 | | 5.67 |

- **The RE halves the OLS star attenuation but stays well behind the state-space model.** It works through the
  same channel as the Kalman filter: it averages several noisy seasons, so the errors in the lag variable matter
  less. The filter does this better (it weights each season by its possessions). This is also why the RE added to
  the state-space model (§11) changed nothing.
- **It fails for players without a history.** With b1 = 0.19 and u_i unknown, forecasts fall to the mean fast
  (top-decile bias +2.13, worse than OLS). That case covers rookies and the initial league in the environment.
- Its intervals are too narrow (85% at a nominal 90%), because û_i is treated as known for three seasons.
- FLAG: a random intercept with a lagged dependent variable is inconsistent in short panels (u_i correlates with
  RAPM_t). Some early folds hit the σ_u² = 0 boundary (convergence warnings). Descriptive benchmark only.
- **Conclusion:** no change; the state-space model stays ahead on every check.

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
| Possessions as a predictor in the θ transition (θ_{t+1} = … + β·poss_t) | not fitted | Beyond the reasons in §6 (the estimated β mostly captures selection, it would extrapolate to w = 0, and agents could exploit the loop): (a) **it would confound the tanking diagnostic**: a tank lineup would also develop the weak players, so tanking for the draft and tanking for development could not be separated; (b) **the environment's possession levels are not the NBA's**: every rostered player gets minutes in every game (the minimum slot weight is 5 MPG, `MODEL_BEST_LINEUP` in constants.py; no DNPs, and empty slots pass their minutes on) [2026-12-11: now 15 slots fitted from season-level minutes, minimum 2.2 MPG, ENV_RECORD §10.6]. Because β·poss shifts the mean, the level matters, and possessions would rise along an episode. Minutes shares do not avoid this, because the environment's shares are never 0. Also, a steady +β·poss works like a player random effect, which left the star gap unchanged (§11), and the survivorship part of the gap (§12) depends on shocks after t, which no predictor at t can capture. |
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

**Decision (user, 2026-12-09): WS/48 and the random effect are dropped.** Their code is in commit a2b6db9. The
script now has section 10 = RAPM only vs RAPM+BPM (figures in `results/state_space_calibration/bpm/`) and
section 11 = survivorship check. The exports (2b) stay RAPM-only until decided.

## 12. Survivorship check: why stars "fade too fast" (section 11, SLURM 22392737, 2026-12-09)
**Hypothesis.** The star panel keeps only players observed in all of t+1 to t+4. Survival depends on what happens
after t, so survivors are the stars with good later shocks. Their later θ estimates then exceed the forecast from t
even under a correct model. Figures are in `results/state_space_calibration/survivorship/`.

**Test A (real data).** Stars are defined without the future: the top 10% of RAPM at t (n = 368). 82% survive four
seasons, against 49% of all players.
- Surprise z one season later (RAPM-only): survivors +0.13 (SE 0.06), later leavers −0.29 (0.12), all stars +0.06
  (0.05). This is the predicted pattern.
- The θ gap at t+4 shrinks as selection weakens:
  - RAPM-only: 0.60 on the 10i panel, 0.43 among stars surviving all four seasons, 0.40 among stars observed at
    t+4;
  - RAPM+BPM: 0.84, 0.65 and 0.57.
- P(playing next season) rises from 0.73 (worst decile of surprise) to 0.93 (best).

**Test B (simulation, 20 leagues per cell).** The RAPM-only model is the truth. Exit uses a logit on the league's
θ_filt and age (FLAG: drops collapse_years and is_rookie; exit is permanent). Minutes are the real season's
possessions resampled and assigned by rank of θ + N(0, η²) league-wide (FLAG: not within team). Diagnostics use
the true parameters.

| | gap t+4 (10i panel) | RAPM t+4 obs − expected | survivors / leavers z(t+1) | P(next), worst / best z decile |
|---|---|---|---|---|
| no exit, random minutes | −0.02 (0.02) | −0.02 | — | — |
| no exit, minutes η=2 | 0.15 (0.02) | 0.18 | — | — |
| exit, random minutes | 0.16 (0.02) | 0.09 | +0.09 / −0.28 | 0.75 / 0.92 |
| exit + minutes η=2 | 0.27 (0.03) | 0.28 | +0.11 / −0.22 | 0.79 / 0.93 |
| **real data** | **0.60** | **0.70** | **+0.13 / −0.29** | **0.73 / 0.93** |

- **Harness valid.** With no selection, the gap is about 0. In every cell, the *true* θ gap of all stars
  (leavers included) is about 0, as it must be. The in-simulation belief equals the `kalman()` filter exactly.
- **The simulated exit matches the real one** on the survivor/leaver surprises and on survival by surprise.
- **Selection explains about half the gap (0.27 of 0.60) at the true parameters.**
- **Refit on simulated exit + minutes leagues (2 reps, indicative):** ρ −0.014, τ² −0.34 (−28%), a0 +0.72,
  Pv −1.3. *Superseded by the 20-league refit test below.*

### 12b. Refit test (section 11, SLURM 22394525, 2026-12-09)
**Question.** On real data the gap is computed with *estimated* parameters, but Test B used the *true* ones. Does
the parameter bias from selection close the rest of the gap? Each simulated league is fitted as the real data are,
and the gap is recomputed with the fitted parameters (filter and forecast both). 20 leagues per exit cell. Log:
`results/state_space_refit_run_22394525.log`. (The Test B table in this run differs slightly from §12, e.g. exit +
minutes 0.296 vs 0.266, because the refits change the random stream.)

| Estimate − truth, mean (SE) | exit, random minutes | exit + minutes η=2 |
|---|---|---|
| ρ | +0.000 (0.004) | −0.011 (0.004) |
| τ² | +0.05 (0.04) | −0.19 (0.04) |
| a0 / Pr | +0.00 / +0.05 | +0.83 / −1.02 |
| mv / Pv | +0.13 / −0.14 | +0.69 / −1.16 |
| Gap t+4, 10i panel: true / fitted parameters | 0.14 / 0.14 | 0.23 / **0.18** |
| Gap t+4, stars observed at t+4, fitted parameters | 0.14 | **0.17** |
| True θ at t+4 − fitted forecast, all stars | −0.00 | **−0.30** |

Real data: gap 0.60 (10i panel), 0.40 (stars observed at t+4).

- **Exit alone biases no parameter.** Expected: exit depends only on observed data (missing at random), which
  the likelihood ignores. The 2-rep ρ bias of −0.020 was noise. All parameter bias comes from minutes that
  follow talent (§6).
- **Parameter bias does not add to the gap; it lowers it slightly** (0.23 → 0.18). The fitted parameters move
  the later estimates as well as the forecast. The rough 0.1–0.2 estimate above was wrong.
- **Mid-career gaps are a source of selection the simulation lacks.** Real data: 0.60 on the 10i panel vs 0.40
  for stars observed at t+4. In the simulation the two panels coincide, because exit is permanent.
- **The gap is not a clean measure of true persistence.** Under minutes selection the fitted forecast for stars
  is 0.30 *above* their true talent at t+4, yet the later estimates still exceed it.
- **Caveat: the truth in Test B is the naive real-data fit,** which §6 shows is itself biased by minutes
  selection (ρ, τ², Pr too low). A consistent truth is the bias-corrected parameters (§6, §8a).

**Conclusion so far (updated after §12b).** Selection is the largest identified part of the star gap, not proof
that persistence is missing. This matches the RE result (§11). Parameter bias does not explain the rest. On the
fairer panel (stars observed at t+4) about 0.1–0.2 of 0.40 is unexplained. This could be missing persistence,
mid-career gaps, selection stronger than these simple rules, or the naive truth used in the simulation. The environment's exit
model uses θ, so the environment reproduces the survivorship part automatically.

### 12c. Where is the right skew? (section 6b, SLURM 22394877, 2026-12-09)
**Question.** Should talent be lognormal (or shocks multiplicative)? Two checks against 20 replicate leagues from
the fitted RAPM-only model, with minutes at random and by talent (η = 2, `simulate_selected`). Log:
`results/state_space_skew_run_22394877.log` (sections 1–6b only).
- **S1 shocks:** one-step z among player-seasons above 3,000 possessions (n = 2,184), where z is mostly the talent
  shock.
- **S2 entry:** filtered θ in a player's first three seasons (n = 3,032).

| | Real | Minutes by talent η=2, mean [2.5%, 97.5%] | Minutes at random |
|---|---|---|---|
| S1 z skewness, > 3,000 poss | −0.01 | +0.01 [−0.08, +0.08] | −0.00 [−0.09, +0.07] |
| S1 z excess kurtosis, > 3,000 poss | +0.13 | +0.03 [−0.14, +0.20] | +0.00 [−0.12, +0.17] |
| S2 θ_filt skewness, first 3 seasons | +0.86 | +0.70 [+0.55, +0.86] | +0.45 [+0.30, +0.63] |
| S2 θ_filt p99, first 3 seasons | 4.00 | 4.01 [3.62, 4.39] | 3.58 [3.34, 3.80] |

- **Shocks are Gaussian.** No skew and no excess kurtosis where the shock dominates. This is evidence against
  multiplicative shocks, which are the same as a log-scale AR(1) (a lognormal latent).
- **The entry tail is the minutes effect.** The early-career p99 matches exactly under minutes by talent and lies
  outside the range under random minutes.
- **The entry skew sits at the edge of the η = 2 range** (weak evidence of mildly skewed rookie talent). The
  replicates use the naive parameters, whose rookie variance is too low (§6); the corrected parameters may close it.
- **Deferred (user, 2026-12-09):** the rerun of Test B and of these checks with the corrected parameters as the
  truth.

## 13. Current state and decision log (2026-12-09)

This section summarises where the model stands, what was decided and why. Details are in §10–12.

**Script.** `models/state_space_rating.py` has 11 sections. Sections 1–9 are unchanged from §4–5b. Section 10 is
RAPM only vs RAPM+BPM, and section 11 is the survivorship check.

**Numbering.** Section numbers in §10–11 of this record refer to the earlier script. The earlier script holds the
WS/48 variant, the three-measurement filter and the random effect, and is preserved in commit a2b6db9.

**Logs.**
- Reference log: `results/state_space_surv_run_22392737.log`.
- Refit test (§12b): `results/state_space_refit_run_22394525.log`.
- Earlier runs:
  - `state_space_bpm_run_22384516.log`
  - `state_space_ws_run_22386285.log`
  - `state_space_3m_run_22388358.log`
  - `state_space_re_run_22391761.log`

Figure folders are under `results/state_space_calibration/`.

### Decisions taken

| # | Decision | Reason (key number) | Evidence |
|---|---|---|---|
| D1 | RAPM stays the anchor of θ (box scores load on θ, never the reverse) | θ stays in RAPM points in every model, so models, rookie priors and the game test compare directly. RAPM is the only measurement built to be on the scale of points per 100 possessions. | §10 |
| D2 | BPM enters as a second measurement with a persistent per-player gap b_i | Without b_i, the RAPM one-step errors were autocorrelated within player (0.087, about 6 SE). With b_i the autocorrelation is −0.003. | §10; log 22392737, section 10c |
| D3 | r = 0 (no within-season RAPM–BPM error correlation) | The rule: free r only if the profile is peaked, recovery works, and the autocorrelations stay below 0.03. r fails the last condition: any r ≥ 0.1–0.2 brings the autocorrelation back and shifts ρ, τ², σ² and k. | §10 |
| D4 | BPM below 50 possessions is treated as missing (heuristic) | BPM there is not Gaussian (kurtosis 77). Estimates barely move with the cutoff at 0 or 150 (ρ 0.900 / 0.897 / 0.893, a0 −2.06 / −2.04 / −1.99). | log 22392737, section 10f |
| D5 | Age curve stays quadratic (no splines) | The splines were not worth the extra parameters (§5). | §5 |
| D6 | **WS/48 dropped** | It adds nothing on actual games: team-season R² 0.619 vs 0.620 for RAPM only, and 0.659 vs 0.667 when added on top of BPM. It also makes the star attenuation worse (top-decile bias three seasons ahead +0.69, against +0.32 for RAPM only). Suspected team component in WS (untested). | §10, §10b; `ws48/4_attenuation_3_ahead_all.png`, `ws48/8_star_trajectory_theta.png` |
| D7 | **Player random effect dropped** | It is significant (LR 16.1, p = 3e-5) but weakly identified: the profile collapses at σ_μ² = 4, and recovery is −1.4 SE. It changes no output that matters: the star gap goes from 0.84 to 0.80, team R² from 0.667 to 0.671, and the lag-correlation profile is unchanged. An extra parameter for no gain goes against the simplicity rule. | §11; `random_effect/3_star_trajectory_theta.png`, `random_effect/4_projected_talent_age25.png` |
| D8 | The star gap is read as mostly a **selection artefact**, not missing persistence | Real data: survivors' surprise one season later is +0.13 and later leavers' is −0.29. The gap shrinks from 0.60 to 0.40 under weaker panel selection. Simulation with the true model and realistic exit and minutes rules gives a gap of 0.27, against 0.60 real. The simulated exit matches the real survivor/leaver surprises and survival by surprise. | §12; `survivorship/1_gap_by_panel_real.png`, `survivorship/2_gap_simulated_vs_real.png` |

### Where the two candidate models stand

From log 22392737; θ is in RAPM points.

| | RAPM only | RAPM+BPM |
|---|---|---|
| ρ / τ² | 0.916 / 1.21 | 0.897 / 1.55 |
| OOS one-step RAPM: RMSE / log score / PIT KS p | 1.873 / −1.994 / 0.008 | **1.837 / −1.975 / 0.68** |
| Median filtered SD, 1st / 3rd season | 1.82 / 1.52 | **1.32 / 1.10** |
| Games (10,829, unseen): corr / slope | 0.381 / **0.93** | **0.397** / 0.85 |
| Team-seasons (270): R² / slope | 0.620 / **1.00** | **0.667** / 0.91 |
| Three seasons ahead: RMSE / top-decile bias | 2.030 / **+0.32** | **2.004** / +0.43 |
| Stars: θ gap at t+4 (10i panel) | **0.60** | 0.84 |
| Rookie a0 / Pr; p99 at age 20 | −1.41 / 3.82; 2.80 | −2.04 / 3.43; 2.14 |
| Selection check η=2: bias in a0 / Pr / τ² | +0.68 / −0.32 / +0.02 | +0.49 / −0.55 / −0.12 |

Figures: `bpm/1_rookie_prior.png`, `bpm/2_attenuation_3_ahead.png`, `bpm/3_test_statistics.png`,
`bpm/4_star_trajectory_rapm.png` and `bpm/5_star_trajectory_theta.png`.

### Open decisions (left for the user; no fitting done)

1. **Which model the exports use (2b).** The contract and exit models need refitting after a switch.
   - *For RAPM+BPM:*
     - better out-of-sample RAPM forecasts and calibration (KS p 0.68 vs 0.008);
     - better team-season R²;
     - about 30% smaller filtered uncertainty.
   - *Against:*
     - its θ spreads teams about 9% too wide (slope 0.91);
     - a larger star gap;
     - a narrower rookie tail, which could understate what a top pick is worth if BPM undervalues raw rookies.
   - *Neither* fixes the minutes-selection bias.
2. **Does selection explain the whole star gap?** Answered in part (§12b): no. Parameter bias does not add to
   the gap. About 0.1–0.2 of 0.40 is unexplained on the fairer panel.
   - *Next test:* repeat Test B with the bias-corrected parameters (§8a) as the truth, adding mid-career gaps.
3. **Selection bias in the parameters.** Settled by §12b (20 reps): exit causes no bias; minutes do (τ² −0.19,
   a0 +0.83, Pr −1.0, ρ −0.011). The §8a correction (minutes only) therefore covers the relevant bias; no
   extension to exit is needed.
   - *Options:* use the §8a corrected parameters in the environment (with η as a sensitivity range), or report
     the bias as a known limitation.
   - For the environment this matters more than the star gap: rookie mean, talent volatility.
4. **Star diagnostics in future figures.** The balanced "10i panel" overstates the gap by construction.
   - *Option:* show the unconditional-star version (`survivorship/1_gap_by_panel_real.png`) or the simulated
     reference next to it.

### Flagged simplifications in the survivorship simulation (§12)

- The exit logit uses θ_filt and age only (it drops collapse_years and is_rookie).
- Exit is permanent (no mid-career gaps).
- Minutes are assigned league-wide rather than within team.
- Possessions are resampled with replacement from each season's real distribution.

## 14. League roll-forward check: the active league's RAPM distribution (2026-12-11, SLURM 22448573)
**Question.** Do the state-space model and the exit model, run together the way the environment runs them,
reproduce the real RAPM distribution of the active league season by season? Code:
`models/sim_cohort_tube.py`, run from `models/` as `python sim_cohort_tube.py [reps]`. Outputs are in
`results/rapm_distribution/`: `sim_vs_real_tube.png/pdf` and `sim_vs_real_quantiles.csv`. The plain real tube is in
`rapm_tube.png` and `rapm_p90_p50.png`.

**Setup.** There are 200 simulated leagues. Each is rolled forward from 2006-07 with no re-anchoring to the data,
using the RAPM-only parameters and the environment's own code: `talent_model` (transition, measurement, Kalman
belief, rookie and veteran samplers), the rookie age sampler, and the exit model scored on the belief.

Each season runs in this order:
1. possessions are assigned and RAPM is simulated;
2. the belief is updated;
3. exits are drawn, weighted by risk and without replacement (as `pick_retirees`);
4. survivors age, evolve and get the belief prediction;
5. rookies enter.

Choices (user-approved; HEURISTIC where marked):
- **League size follows the real data.** Exits and entries equal the real counts of players leaving and appearing
  (about 85 a season; 148 entries in 2017-18). The environment's 60 out of 390 is a 15% rate. Every simulated
  entrant is a rookie, whereas real "new" players also include returnees after a gap, and real "exits" include
  players who later return.
- **Start.** The real 2006-07 players with their real ages. Players with draft_year 2006 draw from the rookie prior;
  everyone else uses `sample_vets`, which gives N(mv, Pv) with a warm-start belief.
- **Possessions.** Each season uses that season's real possession vector, handed out either at random or by the
  rank of θ + N(0, 2²). HEURISTIC: the rank is league-wide, not within team.
- **collapse_years.** HEURISTIC: a simple contract counter. A length is drawn from the real distribution at entry
  and whenever a contract runs out, and it counts down each season. It does not depend on talent.

**The real RAPM level is a normalisation.** Each stint is five players at +1 against five at −1, so adding a constant
to every player changes no prediction. The ridge therefore picks the solution with sum zero. The unweighted mean
of real RAPM is 0.000 in every season. The possession-weighted mean is about +0.5 (0.49–0.59), which is itself
evidence that minutes follow talent. The simulation has no such constraint, so a third variant subtracts each
simulated season's mean RAPM.

Unweighted quantiles over all player-seasons, averaged over seasons. Coverage counts the seasons in which the real
quantile lies inside the 2.5–97.5% range of the 200 simulated leagues.

| | Real | Possessions at random | By talent rank (η = 2) | Talent rank, recentred |
|---|---|---|---|---|
| Median | −0.13 | −0.06 | +0.19 | **−0.15** |
| p90 − p50 | 2.79 | 2.60 | 2.81 | **2.82** |
| p50 − p10 | 2.39 | 2.62 | 2.32 | **2.32** |
| Coverage p10 / p50 / p90 (of 12) | | 10 / 11 / 11 | 2 / 0 / 6 | 11 / 10 / 11 |

- **Recentred talent-rank minutes reproduce the real distribution**: its level, width, right skew and slightly
  negative median, over 12 seasons with no re-anchoring.
- **Random minutes get the level and width but not the shape.** The simulated distribution is symmetric and its
  median sits at about 0.
- **Talent-rank minutes without recentring sit about 0.35 too high.** Stars are shrunk less while poor players are
  pulled toward 0, and nothing forces the mean back to 0.
- This supports §6: minutes following talent explain both the skew and the negative median of real RAPM.
- **Remaining gap.** The real p90 rises to 2.97 in 2014-15, above the range in every variant. It is one or two
  seasons, read as noise for now.
- **Implication for the environment.** θ is defined relative to the average active player, unweighted. If the
  environment's minutes follow talent, simulated RAPM must be recentred the same way before any comparison with
  the data.
- **Caveats.**
  - Parameters are the naive fit, not the bias-corrected ones (§6).
  - Exits are scored on the belief (ENV_RECORD §9.3, V1).
  - Being consistent with the data at η = 2 does not identify η.

## 15. Adopted model: split entry priors + player random effect (2026-12-11, user decision)
**Model C** (`models/state_space_re.py`). It is the RAPM-only model plus two additions:
- separate entry priors for drafted rookies, a0 + a1(age−22) with variance Pr, and undrafted entrants,
  u0 + u1(age−22) with variance Pu;
- the random effect of §11: θ' = c + ρθ + (1−ρ)μ_i + drift + w, with θ₀ = prior + μ_i + x₀ and μ_i ~ N(0, σ_μ²).

The state is (θ, μ) and the filter is exact.

Models compared (same data; A = §4, B = split priors only):

| | A | B | **C (adopted)** |
|---|---|---|---|
| loglik | −11135.1 | −11131.4 | −11129.1 |
| LR test | | vs A: 7.4 (3 df), p = 0.06 | vs B: 4.6, p = 0.016 (50:50 mixture) |
| ρ / τ² | 0.916 / 1.21 | 0.914 / 1.22 | 0.850 / 1.34 |
| drafted rookie: a0 / a1 / Pr | −1.41 / 0.16 / 3.82 | −1.40 / 0.10 / 4.09 | −1.46 / 0.09 / 1.84 |
| undrafted: u0 / u1 / Pu | (pooled with drafted) | −1.99 / 0.35 / 1.53 | −2.15 / 0.38 / 0 (boundary) |
| σ_μ² | | | 2.07 |
| drafted at 20: mean / total SD / p99 | −1.74 / 1.95 / 2.80 | −1.59 / 2.02 / 3.12 | −1.64 / 1.98 / 2.95 |
| lag-1 innovation autocorrelation | 0.012 | 0.011 | 0.010 |

- **Split priors.** The pooled prior mixed two groups:
  - the rookie age slope falls from 0.16 to 0.10;
  - undrafted entrants improve steeply with entry age (u1 = 0.38 a year), as older undrafted entrants are largely
    international veterans;
  - there are 258 undrafted entrants against 639 drafted rookies.
  - The filtered θ of undrafted entrants (−1.00 in their first season) cannot be read as replacement level: with a
    median of 322 possessions their belief barely leaves the prior. Their prior has to be estimated in the likelihood.
- **Weaknesses of μ_i, as in §11.**
  - The profile is flat for σ_μ² between 1 and 3 (within 1 loglik point), and the fit collapses toward Pr = 0 at 4.
  - Pu sits at its boundary (0), so the Hessian is singular. SEs use a pseudo-inverse, and Pu's SE is meaningless.
  - Recovery (5 reps): every parameter is within about 1 SE except log Pr, which hits its boundary in some reps.
- **μ_i does not increase simulated star persistence.** Generative check: 50 synthetic panels on the real panel
  structure; stars are the top 10% of RAPM among players with ≥1,500 possessions.

  | | lag-1 / lag-5 RAPM correlation (≥1,500 poss) | Star RAPM at t / t+4 |
  |---|---|---|
  | real | 0.420 / 0.270 | 4.47 / 2.06 |
  | A | 0.468 / 0.299 | 4.00 / 1.13 |
  | C | 0.463 / 0.291 | 3.96 / 1.05 |

  All models trail the real stars by about 1 point at t+4. Part of that is selection the check leaves out: the
  synthetic panels keep the real possessions and observation pattern, unlinked to simulated talent (§12).
- **Adopted by the user's decision despite D7.** In the simulation, μ_i makes part of talent permanent and
  exits select on it (see ENV_RECORD §10).

**Exports** (all written by `state_space_re.py`; `state_space_rating.py` has `EXPORT = False`):
- `theta_filtered.csv` gains `mu_filt`, `Pmu_filt`, `cov_filt` and `group`.
- `state_space_params.json` is written and copied to `free_agency/samplers/talent_model/`.
- `samplers/primitives/undrafted_age_distribution.json`: the age sampler for undrafted entrants.
- Warm start for initial veterans (HEURISTIC). Element-wise medians of the filtered 2×2 covariance are not a valid
  posterior of the veteran prior: the smallest eigenvalue of prior − S is −0.045. So the simulation uses ONE
  pseudo-measurement of θ, whose noise makes the posterior variance of θ equal P0 = 2.175 (the median of
  established veterans). The belief about μ then follows from the filter.

**Downstream refits:**
- **Exit model.** It is fitted on θ_c = θ_filt minus the season's possession-weighted mean θ_filt over all players
  who played (that mean is 0.45–0.58 by season). The θ coefficient is about −0.40 per point; mean risk 0.157. Out of
  fold: log loss 0.342 (theta set) and 0.447 for the base rate. Files: `build_exit_table.py`, `player_exit_model.py`.
- **Contract table and both contract forests.** In the contract table, rookies with no filter row get the drafted
  prior or the undrafted prior, with variance + σ_μ².

**Backups of the RAPM-only versions:**
- `data/processed/*_rapm_only_backup.*`;
- `samplers/player_exit_model/backup_rapm_only_uncentred/`;
- `samplers/backup_rapm_only_contracts/`;
- `samplers/talent_model/state_space_params_rapm_only_backup.json`.

**Not done:**
- The OOS and calibration checks (§6, §8) for model C. In §11 the random effect left them unchanged.
- (Done 2026-12-11.) The rookie age sampler is now fitted in `state_space_re.py` on drafted rookies only (median 22.0,
  σ 0.076; the old fit on every first season gave 22.7, σ 0.107). `fit_primitives.py` no longer writes it; the old
  file is backed up as `rookie_age_distribution_all_first_seasons_backup.json`. Effect on the simulation: ENV_RECORD §10.4.

## 16. Team-win calibration of θ, and the undrafted entry-age fit (2026-12-11)
`team_win_calibration.py` → `results/team_win_calibration/`. Team rating r = Σ (player's share of team minutes) × θ,
using real minutes. Expected wins use the environment's game model unchanged, P(A wins) = logistic(r_A − r_B), over
each team's real schedule.

| | θ_pred (entering season, out of sample, 2007-08 on) | θ_filt (after season, in sample) |
|---|---|---|
| corr(expected, actual wins) | 0.81 | 0.94 |
| RMSE, wins | 7.9 | 4.8 |
| Binomial noise floor | 4.0 | 3.9 |
| Calibration slope (actual on expected) | 0.81 (SE 0.03) | 0.84 (SE 0.02) |
| SD of expected wins / actual wins | 12.8 / 12.9 | 14.3 / 12.7 |
| Game-level logit scale β (environment fixes β = 1) | 0.75 (SE 0.02) | 0.77 (SE 0.02) |
| RMSE with fitted β | 7.6 | 4.3 |

- **Ranking works.** Out of sample, θ beats last season's wins (corr 0.61, RMSE 11.3) by a wide margin. In sample,
  the fit is close to the binomial floor, partly by construction: RAPM is fitted on these games' margins.
- **The environment's win mapping is too steep.** A rating gap moves win probability about 30% more than in the
  data. β is about 0.75–0.77 and the calibration slope about 0.8 on both versions, so this is not an artefact of
  in-sample fitting.
- Caveats:
  - Games in the environment use true θ, which is more dispersed than posterior means. The environment's win spread
    is therefore, if anything, wider still. β on true θ is not identified here, but should be close, since team
    ratings average out individual errors.
  - Home court: the logit intercept is 0.43–0.45 (home teams win 61%). The environment has none; this barely
    matters for season totals.
- Not changed (user, 2026-12-11: "don't do it for now"; logged as pending in ENV_RECORD §10.7). NOTE: β here is
  estimated on FILTERED beliefs (posterior means), whereas the simulation's games are powered by TRUE θ, so it does
  not transfer one-for-one.

**Undrafted entry ages** (`undrafted_age_distribution.json`, fitted in §15 on 258 undrafted entrants and already
used by the environment's replacement players):
- The mean and SD match the data: 24.63 / 2.27 against 24.64 / 2.38.
- The shape is wrong (pooled χ², p ≈ 4e-10). The data peak sharply at 23–24 (52% of entrants; the lognormal puts
  32% there) and have a thin tail of 30+ veterans (11 players against about 6 expected).
- Since the mean is right, league age is unaffected. The empirical distribution would be the simple alternative.

## 17. Session log, 2026-12-11: results not recorded elsewhere
**(a) Joint estimation of the exit and talent models: not needed.** Question: should the exit model and the state-space
model be estimated jointly, in Stan or by MLE? Answer: two-step.
- Diagnostic: refit the exit logit with θ_filt × P_filt. If exits depend on the belief (MAR), the slope should not
  change with P_filt; if they depend on true θ (MNAR), it should flatten as P_filt grows.
  - Slope by P_filt quartile: −0.56, −0.36, −0.28, 0.00.
  - The P_filt main effect is +1.95, mostly minutes confounding: low-minute players are both uncertain and likely to leave.
- Implied attenuation if exits ran on true θ: about 6%.
- Conclusion: two-step estimation is adequate. A grid-filter joint MLE (θ scalar, so a point-mass filter would be
  exact enough) was planned but not built.

**(b) Possessions as a second measurement, log(poss_t) = δ0 + δθ θ_t + δage age_t + η_t: rejected.**
- θ was redefined as playing time: τ² 4.07, Pr 26.4, rookie p99 7.88, and θ explains 78% of the log-possession variance.
- The MPG hockey stick of §7 (approaches rejected) reappears.
- Innovation autocorrelation: 0.139 for log poss, 0.066 for RAPM.
- Out of sample it is worse: next-season RAPM RMSE 2.020 against 1.873 for the RAPM-only model, and 1.891 even when
  conditioning on the next season's possessions.

**(c) RAPM distribution of the real league** (`results/rapm_distribution/`): tube plots of the median, p10 and p90 by
season, and p90/p50, for players who played. The simulated-vs-real roll-forward is in §14.

**(d) Normalisation fact used throughout.** The own-RAPM ridge solution has an unweighted mean of exactly 0 each season.
The possession-weighted mean is about +0.5 (0.49–0.59): minutes follow talent. The exit logit's centring (§15) builds
on this.

**(e) Filtered μ in the data rises** among players who played, from 0.026 (2006-07) to 0.185 (2017-18): exits select on μ.

**(f) Team-win calibration and undrafted entry ages:** §16. The game-model scale is pending (ENV_RECORD §10.7).

**(g) Draft data facts** (drafted 2006+, n = 612; ENV_RECORD §10.8).
- Spearman with pick: filtered μ −0.04, peak θ_filt −0.31, career-mean θ_filt −0.19, career possessions −0.53,
  entry age +0.54.
- Filtered μ among drafted players has SD 0.72, against a prior SD of 1.44 (heavy shrinkage).

## 18. Back to model B (no random effect); league-rank predictors in the exit model (2026-12-13)
**Decision (user, 2026-12-13): μ_i dropped. The exported model is B** (split drafted/undrafted entry priors, no
random effect; §15). `state_space_re.py` now fits and exports B only. The (θ, μ) code is kept, with σ_μ² = 0, so
that filter is exactly B. The env's `talent_model.py` reduces to B the same way, so no env code changed. Log:
`results/state_space_B_run_22524717.log`.
- B reproduces §15: loglik −11131.41, ρ 0.914, τ² 1.22, a0 / a1 / Pr −1.40 / 0.10 / 4.09, u0 / u1 / Pu
  −1.99 / 0.35 / 1.53 (Pu is now off its boundary), mv / Pv 0.11 / 5.66, P0_vet_belief 2.157.
- Backups of the model C exports: `data/processed/*_model_c_backup.*`,
  `samplers/talent_model/state_space_params_model_c_backup.json`, `samplers/player_exit_model/backup_model_c/`
  and `samplers/backup_model_c_contracts/`.
- Exit table, exit model (θ_c specification) and contract table/forests refitted on B. Exit θ coefficient: −0.41
  per point (−0.40 under C).

**League-rank predictor (user request).** `build_exit_table.py` adds `theta_pct`: the within-season percentile of
θ_filt among all players who played, unweighted, average ties, rank / n. Out-of-fold temporal CV on 2014–2016
(n = 1,413; log `results/player_exit/exit_run_22524751.log`; figure `results/player_exit/exit_by_talent_decile.png`).
All specifications are logits with age, age², collapse_years and is_rookie.

| Specification | log loss | Brier |
|---|---|---|
| base rate | 0.4473 | 0.1374 |
| θ_c (current) | **0.3411** | **0.1045** |
| percentile, linear | 0.3426 | 0.1047 |
| quintile dummies | 0.3430 | 0.1047 |
| θ_c + percentile | 0.3414 | 0.1046 |
| RF on θ_c set | 0.3468 | 0.1069 |
| own RAPM + possessions (not usable in the env) | 0.2674 | 0.0836 |

- **Rank adds nothing over level in the data.** Within a season the percentile is a monotone transform of θ_c
  (Spearman 0.999). Across 2012–2016 the league's θ distribution barely moves, so the two cannot be told apart. They
  differ only if the simulated league's talent level or spread drifts. There, the choice is a modelling assumption
  (exits are competition for a fixed number of roster spots), not something these data identify.
- **The missing information is playing time, not rank.** The observed exit rate by talent decile is non-monotone:
  0.29, 0.21, 0.21, 0.25, 0.24, then down to 0.007. Every θ model under-predicts deciles 4–5 (about 0.19 against
  0.24) and over-predicts decile 1 (0.34 against 0.29).
  - Deciles 3–5 hold many low-possession players whose belief sits near the prior mean (27–37% below 500
    possessions).
  - Within deciles 4–6, exit is 0.55 below 500 possessions and 0.07 above 1,500.
  - Possessions remain excluded on purpose (agents choose them in the env).

**Possessions added to the exit model (user decision, 2026-12-13; exit model ONLY, not the talent or contract
models).** Same CV (log `results/player_exit/exit_poss_run_22525283.log`):

| θ_c + controls, plus | log loss | Brier |
|---|---|---|
| nothing (previous model) | 0.3411 | 0.1045 |
| **possessions, linear (exported)** | **0.2683** | **0.0838** |
| possessions + possessions² | 0.2671 | 0.0836 |
| log possessions | 0.2778 | 0.0858 |

- Linear was chosen for simplicity. The square adds 0.001, and linear needs no rule for 0 possessions (data minimum
  1.5).
- Exported coefficients, per unit:
  - θ_c −0.17 (was −0.41: minutes follow talent, so possessions absorb part of the talent signal);
  - −1.21 per 1,000 possessions;
  - rookie +0.16 (was +1.18);
  - collapse_years −0.95.
- The middle-decile shortfall is mostly gone (decile 5: 0.19 predicted, 0.24 observed; decile 1: 0.26 against
  0.29).
- **Env scale check.** The env credits 5 × slot weight × 82 × 93 possessions: 5,343 for the top slot down to 349 for
  slot 15. The data have p95 5,264 and p5 79. The env has no very short seasons (injuries, mid-season signings), so
  played-player exit risk is lower there.
