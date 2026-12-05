# Free-agency environment: record of changes, reasons and open choices

Last updated: 2026-12-04. Covers one working session on the environment (`free_agency/`), the policy network
(`training_utils/nn.py`) and training readiness (`train_parallel.py`).

Status at the end of the session:
- Every change below was checked with full 10-season episodes driven by random legal actions.
- An RLlib smoke test passed: SLURM job 22230573, 2 PPO iterations, same setup as `train_parallel.py` but on CPU
  with small batches. SLURM reported a 28 GB peak; the true peak was 24 GB, most of it idle Ray workers (section 5).
- After the Ray fix, the real configuration runs (job 22232950): 6 runners, about 15 s per iteration, 20 GB peak.
- The check scripts lived in a temporary scratch folder and were not kept. Each section says what was measured.

Files changed: `free_agency/contracts.py`, `free_agency/env_parallel.py`, `free_agency/player_lifecycle.py`,
`free_agency/season_runner.py`, `free_agency/parameters.py` (with your own edits), `training_utils/nn.py`,
`train_parallel.py` (`ray.init`), `run_training.sh` (8 cores).
Tests in `free_agency/tests/` were already out of date before this session and were not updated.

---

## 1. Choices that deserve consideration

These are the modelling or design decisions made today that change results and that a reader could challenge.
Details are in the sections given.

| # | Choice | Section |
|---|---|---|
| 1 | Empty roster slots: their minutes go to the rostered players **in proportion to slot weight** (heuristic) | 2.4 |
| 2 | Draft order by **discounted expected true-talent path**, γ = 0.9, horizon 12 (not estimated) | 2.6 |
| 3 | The draft (and roster cuts) use **true talent**, while teams only see beliefs | 2.6, 6 |
| 4 | The agent does **not** observe the season; the episode end is a **truncation** | 2.7 |
| 5 | Exit model extrapolated to players **unsigned all season** (outside the training data) | 2.10 |
| 6 | Exactly **60 exits** per season, risk used as a sampling weight, not as a probability | 2.10 |
| 7 | Reward **win_pct^κ + playoff bonus − tax**; prior κ ~ LogNormal(0, 1.0); bonus ~ U(0, 3) | 3 |
| 8 | Fixed-parameter training at **κ = 4** (≈ 8% upper tail of your own prior) | 3 |
| 9 | Policy architecture: **shared player scorer** instead of one output layer | 4.1 |
| 10 | Input scaling constants rounded from one simulated episode | 4.2 |

---

## 2. Environment changes

### 2.1 The free-agent market is sorted by belief, not true talent (`contracts.py`)
- **Problem.** `new_league_state` sorts players by true `RATING`, and the market kept that row order. At reset,
  the rank correlation between market slot and true rating was **−1.00**. The slot index revealed hidden talent,
  which defeated the belief/true-talent split.
- **Change.** `make_free_agent_market_and_mapping` now builds the market and the slot → player mapping from one
  list of ids, sorted by `BELIEF` (best first). Ties are broken at random. `make_free_agent_mapping` was deleted.
- **Why the random tiebreak.** Rookies' belief is the age-only prior, so rookies of the same age tie. A stable
  sort would order them by true talent, because of the initial sort.
- **Result.** Slot order matches belief exactly. Correlation with true rating is about −0.75, which is
  legitimate: belief tracks talent.
- **Note.** When there are more free agents than the 240 slots, the lowest-belief ones are left out.

### 2.2 The market is refreshed at the start of every offseason (`env_parallel.py`)
- **Problem.** The market was only rebuilt inside the free-agency step, so the first offseason round showed last
  season's market. Per offseason:
  - 19–33 slots pointed at players already on a team (drafted rookies in retirees' rows);
  - about 30 real free agents were missing, including every player whose contract had just expired (so, for
    example, players a team held Bird rights on);
  - every row had stale ages and beliefs.
- **Change.** `_setup_new_season` rebuilds the market after contracts, retirements, the draft and cuts.
- **Result.** At every offseason start, no stale rows, no signed players, and market size equals the number of
  free agents.

### 2.3 `IS_ROOKIE` is reset (`player_lifecycle.py`, `player_update`)
- **Problem.** The flag was never cleared. Flagged players grew from 60 to 340 of 390 in ten seasons. The flag
  feeds the exit model.
- **Definition used.** In the data, `is_rookie` means "no NBA history at all"
  (`initial_code/processing/build_contract_table.py`, line 173).
- **Change.** The flag is cleared for players who played this season (`SEASON_POSS > 0`). A rookie unsigned for a
  whole season keeps it, as in the data.
- **Result.** The number of flagged players stays at about 60 per season.

### 2.4 Empty roster slots: minutes reallocated (`season_runner.py`, `player_lifecycle.py`)
- **Problem.** An empty slot played as a rating-0 player. On the RAPM scale (veterans ≈ 0.1, rookies ≈ −1.4) that
  is roughly an average player, better than most rookies. Teams may play with 9 (`_league_ready`). Under a tank
  lineup, slot 10 has the largest weight (38/240), so the phantom player mattered most there.
- **Change.** New `effective_lineup(lineup, filled)` renormalises the lineup weights over filled slots. It is
  used for team strength (`calc_adj_team_ratings`) and possessions (`accumulate_possessions`). Marked
  **HEURISTIC** in code.
- **Result.** Credited possessions equal exactly 5 × games × 93.
- **To defend.** Reallocation is proportional to slot weight. Under a tank lineup, the missing player's minutes
  go mostly to the weakest remaining players. The alternative was a replacement-level rating for an empty slot.

### 2.5 Random tiebreak in the standings (`season_runner.py`)
- **Problem.** `build_standings` and `get_standings_simple` used a stable sort, so ties always went to the lower
  team index. Ties are common with 30 teams, so team_0 systematically received more rank and playoff reward.
- **Change.** Both now sort by wins (or win pct) with a random tiebreak (`np.lexsort`).

### 2.6 Draft value from the talent model (`player_lifecycle.py`, `draft_value`)
- **Problem.** The old value was `θ × discounted years left`, with years left = clip(38 − age, 1, 12). For anyone
  under 26 the clip binds, so age was ignored. For negative θ (most rookies), the product would also rank younger
  players lower.
- **Change.** Value = Σ_{h<12} 0.9^h · E[θ_{t+h} | θ_t, age]: the expected true-talent path under the fitted
  transition. It reuses `talent_model.predict_belief`, whose mean step is exactly E[θ′ | θ]. The value is additive
  in θ, so youth counts in the right direction for negative ratings too.
- **Evidence for age mattering.** From θ = 0, a 19-year-old is expected at +2.0 after three seasons and a
  22-year-old at +0.9. The prior sd is about 2.0.
- **Result (200 simulated draft classes).**
  - Pick number correlates −0.88 with θ and +0.24 with age: talent drives the order, and younger players go
    earlier.
  - Picks 1–10 average θ = +1.35 at age 22.2; picks 51–60 average θ = −3.9 at age 23.8.
- **To defend.**
  - γ = 0.9 and horizon 12 were kept from the old function and are not estimated (marked **HEURISTIC**). They set
    the exchange rate between youth and talent: three years of youth (19 vs 22) is worth about 1.5 points of θ.
    A longer horizon or a higher γ favours youth more.
  - Retirement risk is ignored in the value.
  - The draft uses **true** talent: a perfectly informed draft, while teams only see beliefs. You chose to keep
    this.

### 2.7 Season not observed; episode end is a truncation (`env_parallel.py`)
- **Your decision.** The policy must not condition on the season: behaviour should be the same in season 1 and
  season 10.
- **Consequence handled.** With a fixed 10-season horizon and no season in the observation, a *termination*
  hands the value function an unpredictable "world ends" signal. The end is now a **truncation**, so PPO
  bootstraps the value of the final state, as if the league went on.
- The unused `season` key was removed from the observation space. Evaluation loops stop when `env.agents` is
  empty, which also happens on truncation, so they still work.

### 2.8 Per-agent Bird-rights flag (`env_parallel.py`, `_observed_market`)
- **Problem.** The market showed `BIRD_TEAM` as an absolute team id. The shared policy never sees its own id, so
  it couldn't tell which players it held Bird rights on.
- **Change.** In each agent's view, the column is now 1 if that agent holds the rights and 0 otherwise. The
  internal state is unchanged.

### 2.9 Reward bug: position passed instead of win pct (`season_runner.py`)
- **Problem.** After `reward_func` was changed to take `win_pct`, `build_standings` still passed the standings
  position (1–30). With κ = 6, the last team received 30⁶ ≈ 7×10⁸ and the champion 1: the reward was inverted.
- **Change.** It now passes `win_pct`. Reward correlates 0.89 with win pct in a test season.
- **Implication.** Any run trained between the reward change and this fix learned an inverted objective.

### 2.10 Exit model scored on the season just played (`env_parallel.py`, `player_lifecycle.py`)
- **Problem.** The exit model was fit to predict "season t was the last" from age, filtered talent, contract
  years left (`collapse_years`, 1–5 in the data) and rookie status, all at t, using players under contract only
  (13% exit rate). The env called it after aging and the contract update, so:
  1. **One season late.** It saw age t + 1, evolved talent, reduced contracts and a cleared rookie flag.
  2. **Outside the data.** About 40% of players (every free agent, including just-expired contracts) entered with
     `collapse_years = 0`.
  3. **Fixed count.** Exactly 60 exits were drawn with weights proportional to risk, while the model expected
     124–141. Players aged 38+ had risk ≈ 0.7, yet only 1–4 of about 10 retired, so players reached 45–49.
- **Change.** `pick_retirees` now runs first in `_setup_new_season`, before `player_update` and
  `contract_update`. The chosen rows are passed through `run_rookie_draft` → `churn_player_pool`. Players whose
  contract just ended are scored with 1 year left, which is in the data.

| | Before | After |
|---|---|---|
| Mean risk, players under contract | 0.15–0.20 | 0.10–0.13 (data: 0.13) |
| Exits the model expects per season | 124–141 | 80–91 |
| Oldest player in the league | 43–49 | 39–44 |

- **To defend.**
  - **HEURISTIC (accepted):** players unsigned for the whole season (~23%) have `collapse_years = 0`, outside the
    data. The model extrapolates a mean risk of about 0.55. This is directionally right, since a full season
    unsigned usually ends a career, but the data can't support the number.
  - **APPROXIMATION (still open):** exactly 60 exits, against about 85 expected. Each player's real exit chance is
    therefore about 0.7 × his predicted risk, and a few very old players remain. The 60 exists for bookkeeping
    (retirees' rows are overwritten by the 60 draftees). The fix is independent per-player exits, plus a rule for
    undrafted entrants.
- The model uses true θ where it was fit on filtered θ. The docstring of `utils.exit_risk` already treats this as
  regression calibration.

### 2.11 Observations in real units (`env_parallel.py`)
Your decision: the env returns real units, and all scaling lives in the network (section 4.2).

| Feature | Before | After |
|---|---|---|
| `team_salary` | share of the cap | payroll in $M |
| `cap_projection` | share of the cap | committed $M per future season |
| `standing` | rank / 30 | rank 1–30 |
| `relative_team_strength` | z-score of team belief total | team belief total − league mean |

- `_relative_z` became `_relative` (subtract the league mean).
- **Data written by eval scripts changes units.** `eval_scripts/gather_lineups.py` writes `standing_before_pick`
  (now a rank) and `relative_team_strength` (now rating units). `plot_lineups.py` plots the latter. Older CSVs are
  not comparable, but older runs are invalid anyway (2.9, 2.7).

### 2.12 Printing removed (`season_runner.py`)
`build_standings` printed 30 lines per season in every worker. The line was removed.

---

## 3. Reward and parameter priors (`parameters.py`, `utils.reward_func`)
- **Reward (your change).** win_pct^κ + playoff_bonus · 1[made playoffs] − luxury tax. κ sets how convex the
  owner's payoff is in win pct, not its scale.
- **`draw_new_parameters` fix.** With no seed it fell back to a fixed seed of 18, so "new" parameters never
  changed between episodes. Now `seed=None` gives a fresh draw, and the same seed gives the same parameters.
- **What κ means** (simulated win pct runs 0.26–0.74, 5th–95th percentile). "Marginal ratio" is the value of one
  extra win at .650 relative to at .350:

| κ | Reward at win pct .40 / .50 / .60 / .74 | Marginal ratio | Owner |
|---|---|---|---|
| 0.5 | 0.63 / 0.71 / 0.77 / 0.86 | 0.7× | concave: avoids being bad |
| 1 | 0.40 / 0.50 / 0.60 / 0.74 | 1.0× | linear |
| 2 | 0.16 / 0.25 / 0.36 / 0.55 | 1.9× | mildly convex |
| 4 | 0.03 / 0.06 / 0.13 / 0.30 | 6.4× | strongly convex |
| 6 | 0.00 / 0.02 / 0.05 / 0.16 | 22× | tanking nearly free |

- **Prior on κ (your choice): LogNormal(0, 1.0).**
  - Median 1, 90% interval ≈ [0.19, 5.2], P(κ < 1) = 0.5.
  - It is symmetric in log κ but not in convexity. Tanking is driven by κ − 1, and the right tail reaches much
    stronger convexity than the left tail reaches concavity. Worth stating.
  - **Rejected: Normal(1, 4) clipped at 0.** It puts 31–40% of the mass exactly on κ = 0, where every win pct
    gives the same reward. Its additive scale also suits an exponent poorly.
- **Playoff bonus ~ U(0, 3) (your choice).** Win reward spans only ~0.2–0.7 across the league, so a bonus of 2–3
  makes the reward mostly a playoff indicator. That is wide for exploring, but κ may be hard to identify from
  moments when the bonus dominates.
- **Tax multiplier ~ Beta(1.5, 80)**, mean ≈ 0.018 (unchanged). Payroll rarely exceeds the 120 tax threshold
  (92–112 peak in a test episode), so the tax barely binds.
- **Fixed-parameter training uses the defaults: κ = 4**, bonus 1, tax 0.015. κ = 4 is in the upper tail of the
  prior (P(κ > 4) ≈ 8%): a .500 team earns 0.06. Check this is the owner type you mean to study first.
- The policy does not observe the parameters. You have a separate plan for that.

---

## 4. Policy network (`training_utils/nn.py`)

### 4.1 Shared player scorer (new architecture)
- **Old design.** The market (240 slots × 64 features) was flattened, compressed to 128 numbers, and a single
  128 → 9,622 layer produced every action score. Slot 17's 40 offer scores came from weights used only for slot 17:
  - each slot learned separately what a good offer looks like;
  - rarely chosen slots barely trained;
  - a player's own features reached his scores only through the bottleneck.
- **New design.** One small network scores every player, with the same weights:
  score(i, salary, length) = scorer([e_i, t])[salary, length]. Here e_i is player i's convolutional embedding
  and t the team context (team features plus a market average). The pass and lineup scores come from t, and so
  does the value.
- **Why.** An offer's value depends on the player and on the team, so the policy should be a function of exactly
  those two, with no separate weights per slot. This is the standard pointer-network idea (Vinyals, Fortunato &
  Jaitly, 2015).
- **Size.** The parts that changed went from 3.2M to 33K weights. The whole network is about 150K.
- **Invariant.** The flattened output order (slot · 40 + salary · 5 + length, then pass, then 21 lineups) matches
  `contracts.decode_flat_action`. This was verified. An assert in `setup` checks the action-space size against
  `LeagueConfig`.
- The market average now skips empty slots.
- Explainer page (private to you): https://claude.ai/artifact/TA1fY5KNSFGXQysyYkBEoe
- **Caveat.** No baseline comparison was run, because the old head was replaced as you chose. Defending the
  architecture empirically would need a comparison run.

### 4.2 Input scaling, all in the network
- **Problems.**
  - In the market, age (mean 29, sd 4) and draft pick (sd 19) dwarfed belief (sd 1.8).
  - Four market columns (TEAM, CONTRACT_LEN, SALARY, OFFERS) are always 0 for listed players and only marked empty
    slots with −1.
  - The team branch's LayerNorm standardised each sample across unrelated features, so average age dominated and
    the absolute level of team rating was lost.
- **Change.** One block of fixed (centre, scale) constants at the top of `nn.py`. They are rounded from the spread
  over one simulated episode and are optimisation-only.
  - Market: 7 channels per player: filled flag, belief / 2, (age − 27) / 5, pick / 60, rookie, my Bird rights,
    (belief var − 3). Empty slots are all zero.
  - Team: LayerNorm removed; each feature has its own constant, for example payroll / cap, standing / 30,
    (avg age − 26) / 2, rating features / 5.
- **Result.** Every scaled input has sd of about 0.1–1 over an episode.

---

## 5. Training readiness
- **Smoke test passed** (job 22230573): 2 PPO iterations of about 16 s each. Value loss fell from 3.97 to 0.44;
  entropy 4.2 → 3.6; losses finite.
- **Memory: most of it was Ray's idle workers, now fixed.** `train_parallel.py` never called `ray.init`, so Ray
  counted every core on the node (not the cores SLURM allocated) and started one idle worker per core, about
  45 MB each. Ray alone, with no training, used 15.2 GB on a 256-core node. With
  `ray.init(num_cpus=<allocated cores>, include_dashboard=False)` that falls to 2.4 GB (4 cores).
  - **How it was measured.** SLURM's `MaxRSS` (sacct/sstat) adds up each process's RSS, so memory shared between
    processes is counted several times. The true figure is the job's cgroup (`memory.max_usage_in_bytes`).
    - Smoke test (2 runners, 200-step batch): sacct said 28 GB; the cgroup peak was 24 GB, about 15 GB of it
      idle workers.
    - First real run after the fix (job 22232950; 6 runners, 600-step batch, 8 cores, V100S): cgroup peak
      **20 GB** a few iterations in, while sstat reported 32 GB. About 15 s per iteration. `--mem=64G` leaves
      wide room; it can be lowered once a longer run confirms the peak stays flat.
  - **Changes made.**
    - `train_parallel.py` calls `ray.init(num_cpus=len(os.sched_getaffinity(0)), include_dashboard=False)`.
    - `run_training.sh` asks for `--cpus-per-task=8`: 6 runners at 1 core each, plus the driver/learner. With
      Ray now limited to the allocated cores, 6 runners on 4 cores would wait for resources forever.
      `check_cuda.py` starts its own unrestricted Ray, prints the whole node's CPUs (e.g. 24), and shuts it down
      before training: that printout is not the training's Ray.
  - **Smaller memory costs, not fixed.**
    - RLlib's GAE connector computes values over the whole train batch with autograd on, about 0.3 MB per
      sample, so about 5 GB at 18,000 transitions.
    - The action mask is float64: 9,622 entries, 89% of the 85 KB observation per agent-step.
    - Neither matters at the current peak.
- **CPU, not memory, limits the number of env runners.** Each runner simulates on one core; runners beyond the
  allocated cores share time and add memory without speed. The batch per iteration is runners ×
  `rollout_fragment_length` (6 × 100 = 600); change both together.
- **Do not continue old checkpoints.** They were trained on an inverted reward and termination at season 10, and
  they don't fit the new network.
- `train_parallel.py` ignores `--exp-name`. Every run writes `./rllib_checkpoints/saves` and the same CSV, so
  simultaneous runs overwrite each other.

## 6. Still open (found in the review, not done)
- Exits fixed at 60 (2.10).
- **Roster cuts in the draft (`find_cuttable_player`) use true rating**, like the draft itself.
- Seeding is not reproducible. Most randomness uses the global `np.random` or an unseeded `default_rng()` per game
  chunk; `reset(seed)` reaches only `resolve_offers`.
- Discounting is per environment step, and the number of free-agency rounds varies (2–9), so how much a season's
  reward is discounted depends on how long free agency took.
- `my_team` contains only beliefs. The agent sees no ages, salaries or contract lengths for its own players, only
  the total cap projection.
- `tests/test_season_runner.py` and `tests/test_player_lifecycle.py` call functions with outdated signatures.
- Small items:
  - the failsafe in `step` is off by one (lineup action 0 slips past it; `submit_offer` still rejects it);
  - `handle_signing` is dead code with different cap rules;
  - `make_worst_lineup_dict` returns the best lineup (unused);
  - `train_parallel.py` mixes old- and new-API leftovers.
