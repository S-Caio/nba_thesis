# Free-agency environment: record of changes, reasons and open choices

Last updated: 2026-12-11 (latest: section 10; SESSION LOG of 2026-12-11: section 11). Sections 1–8 cover one working session on the environment (`free_agency/`), the policy network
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

---

## 7. Second-round picks: exclusive draft rights instead of guaranteed contracts (2026-12-06)
- **Problem (eval diagnostics, `eval_scripts/plot_contracts.py`).**
  - All 60 picks got guaranteed 4-year contracts and a roster spot. A full team cut a player to make room.
  - About 2.2 contracts expire per team each season, and 2 rookies arrive per team. Teams therefore entered free
    agency with 0.92 open slots on average, and 52% were already full.
  - Only 8.6% of roster spots were filled through free agency. Re-signing was almost absent (0.7% of expiring
    contracts).
  - A runtime test that drafted only the first round tripled free-agency activity (25.6% of roster spots). It left
    re-signing and season-to-season persistence nearly unchanged, so the crowd-out is real but is not the cause of
    low persistence.
- **Change.**
  - Round 1 (picks 1–30) is unchanged.
  - A round-2 pick gets no contract and no roster spot. He stays in the free-agent pool, and the drafting team holds
    **exclusive rights** to sign him during that offseason's free agency.
  - Files:
    - `state.py`: new `LeagueState.draft_rights`, one team id per player row. It is kept outside `players`, so
      observation shapes are unchanged.
    - `player_lifecycle.py`: `assign_rookie_draft` sets the rights; `churn_player_pool` clears them for reused
      rows.
    - `contracts.py`: the mask blocks bids on another team's pick, and `submit_offer` rejects them. Rights are
      cleared in `update_bird_at_the_end_of_free_agency`.
    - `env_parallel.py`: passes the slot mapping to the mask, and handles the observed flag (below).
- **To defend.**
  - Rights last for **one offseason** only. An unsigned pick becomes an ordinary free agent next offseason. Real
    draft rights last longer ("draft and stash"); this is the simple version.
  - The holder bids on the normal salary and length grid under the normal cap rules. No one else may bid, so the
    holder can sign him cheaply.
  - **Observation:** the market's "I hold this player's Bird rights" flag now means "I hold rights to this player
    (Bird or draft)". Same column, same shape.
  - **Exit model:** a pick left unsigned all season has `collapse_years = 0` and `is_rookie = 1`. That's the
    extrapolated region of §2.10 (risk ≈ 0.55), so many unsigned picks leave after one season.
  - The current checkpoint was trained without this rule. It still runs, because shapes are unchanged, but its
    behaviour under the rule isn't equilibrium behaviour. Retrain before drawing conclusions.
- **Checked** with random legal actions over 27 drafts:
  - exactly 30 picks with rights per draft, all unsigned at the draft;
  - a pick is only ever signed by his holder, and bids by other teams are masked;
  - all rights are cleared when free agency ends;
  - observation shapes are unchanged.

## 8. Own roster observed as a player matrix; 5-year contracts reserved for Bird rights (2026-12-06)
- **Problem.**
  - `my_team` held only the 10 beliefs. The agent could not see contract lengths, salaries or ages, so it could
    not tell who was about to expire, and it could not plan a re-signing (open item in §6).
  - Separately, diagnostics show almost no re-signing (0.7% of expiring contracts). The incumbent had no edge:
    offers are ranked by salary × length, so good players were taken by whoever offered the longest maximum deal.
    Simulated contracts for young players are also too long: 4–4.4 seasons, against about 2.5 in the 2012–18
    contract data.
- **Change 1: observation (`env_parallel.py`).**
  - `my_team` is now a matrix of shape (players_per_team, N_OBS_PLAYER_COLS): one row per roster slot, best belief
    first, in **the same row format as the market**.
  - One helper, `_observed_players`, builds both the market and the roster. It replaces RATING with BELIEF and
    turns BIRD_TEAM into the "I hold rights" flag. Empty slots are −1.
- **Change 2: network (`training_utils/nn.py`).**
  - The roster goes through the **same per-player encoder** (Conv1d) as the market. Its mean over filled slots
    enters the trunk next to the market summary.
  - CONTRACT_LEN (/5) and SALARY (/20) are new shared channels. They are 0 for free agents and informative for
    the roster.
  - The old flattened `my_team` beliefs were removed from the team features.
  - Roster channels have sd 0.24–0.86 on real observations.
  - **Widened** at your request, about 1.5× every width: player embedding 64→96, conv 64→96, hidden 128→192,
    trunk 256→384. Depth is unchanged. About 362K weights (166K before widening). CPU inference is roughly 2×
    slower, so use `--gpu` for eval rollouts.
- **Change 3: contract rule (`contracts.py`, `constants.py`).**
  - `LeagueConfig.bird_only_length = 5`: only the team holding a player's Bird rights may offer the longest
    contract. Enforced in the mask and in `submit_offer`.
  - This mirrors the NBA's extra year for the incumbent. It gives the incumbent an edge in the salary × length
    ranking, and it shortens the maximum deal everyone else can offer.
  - Second-round draft rights (§7) do not count as Bird rights here.
- **Consequences.**
  - The observation shape and the network changed, so **old checkpoints no longer load**. Retrain before running
    the eval scripts again.
  - Not run: an RLlib training smoke test.
- **Checked:**
  - one full episode with random legal actions: all observation shapes match the space; the `my_team` rows equal
    the roster's contract data; 5-year offers are masked unless the bidder holds Bird rights; all 17 five-year
    contracts signed went to Bird-rights holders;
  - forward pass, value and backward pass on 90 real observations are finite.

## 9. Season-dependent effort and the talent drift: diagnosis (2026-12-09, no env changes yet)
- **Symptom (eval 26_12_08, 1,000 episodes).** Effort rises over the episode. In the weakest strength quintile, mean
  effort is 0.43 in season 0, 0.49 in season 3 and 0.83 in season 9. True talent rises in every quantile over the
  same seasons.

### 9.1 The history inputs give away the season
- `history_mask` is `min(season, 3)` ones, and `nn.py` feeds it and `has_history` straight into the team encoder.
  The policy can therefore tell seasons 0, 1, 2 and 3+ apart.
- None of the four history keys is used by the reward or the dynamics. They exist only in the observation.
- This explains part of the gap between seasons 0–2 and 3, but not the rise from season 3 to 9: the inputs are
  identical in every season from 3 on.
- **Agreed fix, not done yet:**
  - fill the history at reset: win pct ~ Beta(4, 4) iid per slot; team rating = current belief sum + Normal(0, σ),
    a **HEURISTIC**;
  - drop `history_mask` and `has_history`;
  - first, a counterfactual eval of the current checkpoint with the history inputs filled in seasons 0–2.

### 9.2 Why true talent rises: the exit side of the environment, not the talent model
- **The transition matches the fit.** `useful_objects/talent_model.py` reproduces `initial_code/models/
  state_space_rating.py` exactly. Under the fitted transition with no selection, a rookie entering at 23 (mean
  −1.25) peaks at −0.26 at age 27 and falls to −1.9 by 36. The transition alone pushes the league down.
- **The original model, replayed on the real panel, drifts down.** True θ was simulated with the fitted model, using
  each player's real entry season, age and seasons played (50 replications). Mean true θ of players who played:
  −0.07 (2006-07) → −0.54 (2017-18).
  - Filtered θ in the data is flat at about −0.14 from 2007-08 on.
  - So the real league is held level by **talent-based exits**. The talent model has no exit mechanism of its own; the
    environment's exit rule sets the level.
- **Turnover accounting.**

| | Data (filtered θ, players who played) | Env, baseline (true θ, all 390 players) |
|---|---|---|
| Leave rate | 0.15 | 0.15 (exactly 60 a season) |
| Mean of leavers | −1.00 | −1.51 |
| Mean of entrants | −1.27 | −1.24 |
| Level over the seasons | flat, −0.14 | −0.08 → +0.30 |

  - In the data, leavers are better than entrants, so turnover pulls the mean down by about 0.04 a season. Stayers'
    growth offsets this.
  - In the environment the sign is flipped.
- **The unsigned pool.** 24% of the environment's pool (about 93 players, mean θ −1.95) is unsigned all season and
  stays in the pool. Such players have no counterpart in the data. They leave at 37–40% a season (risk extrapolated
  at `collapse_years = 0`, §2.10) and make up about 60% of exits. Signed players leave at only 8%.
- **The age profile at season 9 (rostered, true θ)** is far above the data at older ages: 34+ is at +0.90, against
  about 0.02 in the data (filtered θ). Among veterans in the data, age explains only 0.5% of the variance in θ
  (−0.23 at 22, +0.24 at 30, 0.02 at 36).

### 9.3 Variant tests (current checkpoint, 150 ten-season episodes each, one mechanism patched per variant)
- **Setup.** The policy is held fixed, so these show talent dynamics, not equilibrium behaviour. The runs
  monkeypatched the code in-process; no repo file was changed.
- **Variants.**
  - V1: the exit model scored on BELIEF instead of true θ. It was fit on filtered θ.
  - V2: players unsigned all season scored with `collapse_years = 1` instead of 0.
  - V3: V1 + V2.
  - V4: V3 + initial veterans' θ conditional on age (the data's veteran profile, quadratic, **diagnostic only**).
  - V5: V3 + independent exits, each player with probability = risk. **Entrants = exits** keeps the pool at 390;
    picks beyond 60 enter undrafted. This entry rule is a diagnostic choice, not decided.
  - V6: V3 + V4 + V5.

| Variant | Mean θ, all (season 0 → 9) | Mean θ, rostered | Mean of leavers | Exits per season |
|---|---|---|---|---|
| V0 baseline | −0.08 → 0.30 (+0.38) | 0.48 → 0.99 | −1.51 | 60 |
| V1 belief | −0.08 → 0.15 (+0.23) | 0.48 → 0.86 | −1.29 | 60 |
| V2 unsigned = 1 | −0.09 → 0.30 (+0.39) | 0.48 → 0.97 | −1.47 | 60 |
| **V3 = V1 + V2** | −0.11 → 0.10 (**+0.21**) | 0.46 → 0.80 | −1.17 | 60 |
| V4 = V3 + age vets | −0.11 → 0.09 (+0.20) | 0.46 → 0.80 | −1.16 | 60 |
| V5 = V3 + independent exits | −0.11 → 0.22 (+0.33) | 0.45 → 0.83 | −1.11 | about 80 (21%) |
| V6 = all | −0.08 → 0.21 (+0.29) | 0.48 → 0.82 | −1.10 | about 80 (21%) |

- **Conclusions.**
  - Scoring the exit model on belief is the only change that helps much: about 40% of the rise. It is also the
    consistent choice (fit on filtered θ; decisions are made on perceived talent).
  - The unsigned extrapolation and the age-conditional initial veterans barely matter.
  - Independent exits make the drift *worse*. The 21% turnover makes the league younger, and young players grow
    fast: an entrant gains about +0.45 in his first season.
  - No variant is flat. Under V3 the level still rises about 0.02 a season and is still rising slightly at season 9.
    The environment's stationary talent distribution is above the data's start.
- **Open decisions.**
  1. Adopt belief-based exit scoring.
  2. How to make season 0 stationary:
     - start from the environment's own stationary talent distribution, for example a policy-free talent and age
       burn-in of the player pool;
     - or change the entry and exit rules, so that the data's cross-section is stationary.
  3. Comparing levels with the data is approximate. The environment's pool (390 players, 300 roster spots, a
     persistent unsigned pool) is not the data's population (about 467 players who played a season).
- **Files** (outside the repo): `~/scratch_talent_diag/` (`talent_variants.py`, `analyse.py`, `tv_out/*.parquet`).

### 9.4 Change made: exits scored on the filtered belief (2026-12-09)
- **Change.**
  - `utils.exit_risk` scores on BELIEF instead of true θ (RATING).
  - The Kalman measurement update was split out of `player_update` into a new `player_lifecycle.observe_season`.
    `_setup_new_season` now runs `observe_season` → `pick_retirees` → `player_update`, so exits are scored on the
    belief **including the season just played**: the filtered θ the exit model was fit on
    (`initial_code/models/player_exit_model.py`, `theta = theta_filt`).
  - `player_update` keeps the rest: clearing the rookie flag (after scoring, since the model uses rookie status at t),
    aging, evolution and the prediction step.
  - Legacy `env.py` calls `observe_season` before `player_update`, so its behaviour is unchanged.
- **Not changed.** Unsigned players are still scored at `collapse_years = 0`. Exits are still exactly 60.
- **Check.** 20 episodes of the 26_12_08 checkpoint on the new code: mean θ of all players −0.07 → 0.18, leavers
  −1.33, matching V1 within noise.
- **Previous run (job 22328158, 8,394 iterations, ended at the 20 h limit).**
  - Entropy fell from 3.8 to about 0.30 by iteration ~5,000 and stayed there.
  - Value explained variance plateaued at about 0.65 from iteration ~1,000, with mild drift after 6,000 (value loss
    0.12 → 0.15).
  - Episode return was flat throughout (62–64). It is uninformative here, since win pct sums to a constant across
    the league.
  - In the 200-iteration evaluations, win-pct spread was higher in seasons 0–2 than in 3+ from iteration ~400 on.
  - So convergence was at about 5,000–6,000 iterations.
- **Backups.** Checkpoint `rllib_checkpoints/saves_26_12_08_true_theta_exits/`; evaluation CSV
  `logs/run_training/eval_win_pct_22328158.csv`.
- **New training run:** job 22382992 (from scratch; observation and network unchanged; history fix not included).

### 9.5 Change made: the history window starts full (2026-12-09)
- **Change.**
  - `state.new_league_state` draws the past seasons at creation: win pct ~ Beta(4, 4), and team rating (belief sum)
    ~ N(5.5, 3.8²), iid per slot. **HEURISTIC**: the rating parameters are full-roster belief sums in the 26_12_08
    eval, seasons 3+.
  - "Current belief sum + noise" was dropped: at reset a team holds only its endowment (0–10 players), so the sum
    is about half a roster.
- **Removed.**
  - `has_history` and `history_mask` are gone from the observation space and `observe()`, with
    `_compute_history_mask`.
  - In `nn.py`, both keys are gone from `TEAM_KEYS`, along with the mask multiply.
  - `team_has_history` stays in the state; it is harmless.
- **Not done:** the counterfactual eval on the old checkpoint (skipped at your request).
- **Checked:**
  - a full random-action episode: observation keys and shapes match the space; the window is full of draws at
    reset; each real season replaces one draw;
  - the network's forward and backward passes are finite.
- **Consequence.** Old checkpoints no longer load: the team input is 4 numbers shorter.
- **Training:** job 22383147, with §9.4 and §9.5 (job 22382992 was cancelled).
- **Possible avenue, not adopted: drop the history inputs entirely.**
  - **Why.**
    - `win_pct_history` and `rating_history` are not used by the reward or the dynamics. With the draws they are
      noise in the early seasons.
    - A purely Markov policy (actions depend only on the payoff-relevant state, as in Maskin–Tirole) needs no
      heuristic and is easier to defend.
  - **Tanking can still be learned.** The return carries the delayed payoff from a pick, and the current state
    carries its consequence: the rookie in `my_team`, with his pick number. A rookie's belief is only the age prior,
    so the pick-number column is what reveals his value.
  - **When history would become payoff-relevant:** multi-season lottery odds, anti-tanking penalties, traded
    future picks. Then the exact quantity should be observed as state, not a generic history.
  - **Rejected alternative: a recurrent (GRU/LSTM) policy.** Its zero initial state is a clock of its own and can
    count seasons, so season dependence would likely grow. It is history-dependent by design, and needs a stateful
    module and sequence batching.
  - **Cost of switching:** delete the two keys from the observation and `TEAM_KEYS`, then retrain.

## 10. New league structure: random effect, 15 slots, no unsigned pool, elastic replacement (2026-12-11)
These are user decisions. The talent-model side is in STATE_SPACE_RECORD §15.

### 10.1 Changes
- **Talent model** (`useful_objects/talent_model.py`). Model C: (θ, μ) with a permanent level μ.
  - New player columns: MU (true μ), BELIEF_MU, BELIEF_MU_VAR, BELIEF_COV. All are hidden from agents
    (`OBS_PLAYER_COLS` is unchanged).
  - A belief is the tuple (m, mm, v, vm, cv), in `BELIEF_COLS` order.
  - Entrants come from three priors: drafted rookies, undrafted replacement players (new, `sample_undrafted`), and
    initial veterans.
  - The veterans' warm start is one pseudo-measurement of θ. HEURISTIC; it is the old warm start when σ_μ² = 0.
  - `draft_value` uses the expected path with true μ (perfect scouting, as before).
- **Roster size and league size** (`constants.py`).
  - `players_per_team = ROSTER_SLOTS = 15`.
  - `n_players = n_teams × players_per_team = 450`: no unsigned pool.
  - `n_free_agents` is still 240 (450 − 7·30), so the action space is unchanged.
  - The initial endowment is 7 players a team; the other 240 start as free agents.
- **Lineups.** The best lineup is the 10 old weights padded with five zeros. The worst lineup is that one reversed over
  all 15 slots, so the five best-believed players sit. Interpolated lineups (0 < w < 1) give every slot some minutes;
  only w = 0 and w = 1 bench five players.
- **Exits** (`player_lifecycle.pick_retirees`, `utils.exit_risk`).
  - Each player exits independently with probability equal to his risk (Bernoulli draws), so the count varies.
  - The risk is scored on the belief centred on the possession-weighted mean belief of players who played, as the
    exit model is now fitted.
  - Every player is under contract at season end (this is asserted), so the old collapse_years = 0 extrapolation is
    gone.
- **Elastic replacement** (`churn_player_pool`).
  - 60 players are drafted every season.
  - More than 60 exits: the extra rows get undrafted replacement players, who enter as free agents with pick 61.
  - Fewer than 60 exits: the draftees also replace the lowest-belief free agents, who leave the league. The pool stays
    at exactly 450.
  - `state.turnover_log` holds the counts.
- **Free agency ends only when every roster is full** (`contracts.make_action_mask_free_agency`, `env._league_ready`).
  - Pass is allowed only when a team's roster is full, or when no signing is legal.
  - HEURISTIC: second-round draft rights lapse once the holder's roster is full. Without this, a pick nobody may sign
    could leave a team that must fill its roster with no legal move.
- `nn.py`: `n_players_team` is scaled by 15.
- **Old checkpoints no longer load**: the roster observation now has 15 rows.

### 10.2 Checks
- **Smoke test** (`~/scratch_talent_diag/smoke_new_env.py`). Random legal actions, full episodes. Invariants hold:
  - 450 players;
  - every roster exactly 15 when free agency ends;
  - nobody unsigned at season end;
  - valid belief covariances.

  Free agency takes 11–15 rounds. A 10-season episode takes about 1 s.
- **Steady state** (`steady_state_random.py`, `analyse_ss.py ss_new_out _new`). 200 episodes × 30 seasons with
  RANDOM legal actions; the trained policy cannot run here. Filtered belief of players who played, compared with the
  data's league of all players who played (474 a season). Data θ_filt is from model C.

| | Data, all who played | Env, seasons 0–2 | Env, seasons 20–29 | (old env §9, seasons 20–29, vs data top 300) |
|---|---|---|---|---|
| mean / p10 / p90 | −0.15 / −2.17 / 2.38 | −0.07 / −2.39 / 2.41 | 0.00 / −2.29 / 2.47 | 0.76 / −1.52 / 3.19 (data 0.37 / −1.94 / 2.93) |
| SD | 1.86 | 1.89 | 1.89 | 2.06 |
| mean age; share ≤23 / ≥32 | 27.0; 0.23 / 0.16 | 27.2; 0.21 / 0.16 | 27.2; 0.20 / 0.15 | 27.8; 0.20 / 0.19 |
| belief by age 23–25 / 26–29 / 30–32 / 33+ | −0.36 / 0.22 / 0.18 / 0.02 | −0.18 / 0.14 / 0.12 / 0.02 | −0.25 / 0.25 / 0.41 / 0.32 | |
| rookie gap | −1.21 | −1.30 | −1.36 | |
| leave rate; mean belief of leavers | 0.18; −0.99 | 0.13; −1.01 | 0.13; −0.82 | |

- **The level is close to stationary.**
  - The mean belief drifts +0.07 over 29 seasons and is flat after about season 10. The old environment drifted
    +0.33 among players who played.
  - True θ: −0.07 → +0.03.
  - Spread, age structure and rookie gap match the data closely.
- **Turnover.**
  - About 60 exits a season (13%), with about 3 undrafted entrants and about 2.5 forced-out free agents.
  - The data's 18% includes temporary gaps (about 15 returnees a season, roughly 3%).
- **Mean true μ rises from 0.00 to 0.31 by season 15, then holds.** Exits select on a belief that includes μ, so
  low-μ players leave. This is the random effect's main consequence in the simulation.
- **Remaining gap: old players are still too good.** At 30–32 and 33+ the beliefs are about +0.25 to +0.30 above the
  data, far less than the old environment's +1.37 at 33+.
- **Caveat.** Under random actions all 450 players play (no bench). A trained policy that benches players would
  change who is observed and how exits select.

### 10.3 Not done
- No training run on the new environment yet.
- Eval and plot scripts in `eval_scripts/` may assume 10 slots or the old `pick_retirees` signature; not checked.
- `env.py` (legacy) and `free_agency/tests/` were not updated (the tests were already out of date).

### 10.4 Warm vs cold start; drafted-only rookie ages; cuts (2026-12-11)
Runs: `steady_state_random.py ... warm|cold` and `compare_warm_cold.py` (200 episodes × 30 seasons each, random legal
actions). Both use the new rookie age sampler, fitted on drafted rookies only (STATE_SPACE_RECORD §15).
- **Cold start.** Diagnostic only: the initial veterans' belief is the veteran prior itself.
  - At season 0, cold gives a compressed belief spread (SD 1.56 vs 1.92) and a larger belief error (RMSE 1.75 vs 1.35).
  - By season 3 the two runs are identical, and seasons 20–28 are identical on every measure.
  - The warm start only matters for the first two or three seasons. There, a cold start makes all initial veterans
    look the same in season 0's free agency (belief = mv), so agents would sign them blind. The warm start stays.
- **Drafted-only rookie ages bring back a level drift.**
  - Mean belief among players who played goes from −0.09 to +0.13 by season 10, then holds at about +0.15 (data
    −0.15). With the old rookie ages it went from −0.07 to 0.00.
  - The league is younger than the data: mean age 26.6 against 27.0.
  - Cause: the entry mix. The environment drafts 60 a season into 450 (13%). Exits average about 55, so undrafted
    replacements almost never enter (about 1 a season) and about 6 free agents are forced out instead.
  - The data have about 54 drafted (11%) and 23 undrafted (5%, mean entry age 24.6) a season among about 474, plus
    about 15 returnees.
  - The old age sampler (every first season) had mixed those older entrants into the "rookie" ages.
  - Not fixed: a decision for the user (e.g. a smaller draft so that undrafted entrants fill more).
- **Cuts.** The first-round cut rule (`find_cuttable_player` / `cut_player`) is unchanged. It almost never triggers:
  0.2 a season in season 0, about 0.01 afterwards. By the draft, expiring contracts have already freed roster spots.

### 10.5 Correction to 10.4: random lineups, not the draft, caused the low exits (2026-12-11)
The runs in 10.3–10.4 also chose the lineup at random, as a mix of the best and worst weights. On average that spreads
minutes almost evenly and ignores belief: corr(belief, poss) is 0.04, against 0.52 in the data. The centred belief
used by the exit logit then sits about 0.9 above the data's (median θ_c −0.13 vs −0.99), so exit risk falls from 0.157
to 0.123. Shifting θ_c down by that gap restores 0.155.
Rerun: `steady_state_random.py 50 <seed> ss_best_out/... warm best 10` (the coach always plays MODEL_BEST_LINEUP,
contract actions random), 200 episodes × 10 seasons. Environment season t is compared with data season 2006-07 + t.

| | env, best lineup (seasons 0–9) | data (2006-07 to 2015-16) |
|---|---|---|
| Exits a season | 73–85 | 53–84 (permanent last season) |
| Undrafted entrants a season | 13–25 | about 23 |
| Forced-out free agents | about 0 | none |
| Players who played | 300 (slots 11–15 have weight 0) | 441–492 |
| corr(belief, poss) among those who played | 0.65–0.72 | 0.52 |
| Mean belief among those who played | 0.80, 0.65, 0.58, then 0.55–0.63 | top 300 by poss: 0.27–0.47 |
| Mean age among those who played | 27.5 → 26.6 | top 300: 27.0–27.5 |

- The exit count and the entry mix now match the data. The draft-size question in 10.4 came from random lineups and is withdrawn.
- New issues:
  - 150 rostered players a season get no possessions. About 31 of the roughly 77 exits are among them, scored on a
    belief with no new measurement, and the exit logit was fitted only on players who played.
  - Players who played sit about 0.3–0.5 above the data's top 300 from season 0 on. This is a level gap, not a drift.
    A likely cause: the environment hands out minutes strictly by belief rank, while real minutes follow belief less
    closely. Not verified.
  - The league gets younger over the first four seasons.

### 10.6 Lineup weights fitted for 15 slots (2026-12-11)
`initial_code/models/fit_lineup_weights.py` computes the season-level mean share of team minutes by within-team rank
(season_minute_files, 2006-07 to 2017-18, 360 team-seasons). It keeps the top 15 and renormalises: ranks 16+ hold 1.4%.
- Minutes per game: 33.6, 30.7, 27.9, 25.4, 22.7, 19.9, 17.4, 15.0, 12.5, 10.1, 8.1, 6.4, 4.8, 3.3, 2.2.
  - Sum: exactly 240.
  - Every one of the 21 LINEUP_OPTIONS sums to 240, as does `effective_lineup` on a short roster.
  - The weights are stable by season, with mild flattening after 2014.
- They replace the per-game medians for 10 slots (38, …, 5, then zeros). A slot is a season-long role; the per-game
  rank reshuffles from game to game. Side effect: the top of the curve is flatter, since rank 1 falls from 38 to 33.6,
  so stars weigh less in team strength and the best-vs-worst tanking range narrows.
- Check: best lineup, random contracts, 200 episodes × 10 seasons; env season t vs data 2006-07 + t
  (`ss_best15_out`).

| | env | data |
|---|---|---|
| Players who played | 450 | 441–492 |
| Possessions per team-season | 38,130 | 37,734 (the 2011-12 lockout lowers it) |
| Possessions p10/p25/p50/p75/p90 | 528/1012/2388/4036/4870 | 224/845/2315/3870/4865 |
| Exits a season | 66–74 | 53–84 |
| Undrafted entrants | 7–14 | about 23 |
| Mean belief, players who played | −0.09 → 0.00 | 0.04, then −0.07 to −0.19 |
| Possession-weighted mean belief | 0.79–0.93 | 0.43–0.56 |
| corr(belief, poss) | 0.78–0.85 | 0.49 |
| Mean age | 27.0 → 26.1 | 26.9–27.2 |

- Remaining gaps:
  - Minutes follow belief too closely, because slots are assigned strictly by belief rank. The centring mean of the
    exit logit is therefore about 0.35 too high, and centred beliefs are about 0.3 too low.
  - The league gets younger, by 0.9 years over 10 seasons.
  - Undrafted entry is about half the data's.
  - Belief level drifts up about 0.1 over 10 seasons, while the data drift down about 0.2.

### 10.7 PENDING (user: "don't do it for now"): game-model scale (2026-12-11)
The environment plays games with P(A wins) = logistic(r_A − r_B), r = lineup weights · TRUE θ, so the scale is β = 1.
The team-win calibration (STATE_SPACE_RECORD §16, `initial_code/models/team_win_calibration.py`) prefers
β ≈ 0.77 (SE 0.02), with a calibration slope of about 0.84, so the environment's win mapping looks about 30% too steep.
**Caveat:** that β was estimated on FILTERED beliefs (posterior means θ_filt, and θ_pred), with real minutes as weights.
The simulation's games are powered by TRUE θ. True θ is more dispersed than posterior means, so β on true θ is not
identified by this check; with posterior means it is if anything understated, though team averaging over about 15
players dilutes the difference. Before adopting a β, check it in the simulation itself: regress simulated wins on
team ratings built from the environment's BELIEFS, and compare the result with this β.

### 10.8 Draft board: rank of μ + rank of youth (2026-12-11, user decision)
`player_lifecycle.scouting_score(mu, age) = rankdata(mu) + rankdata(-age)`; the highest score is picked first. It replaces
`draft_value`, the discounted expected path of TRUE θ, which was perfect scouting including the rookie's transitory form.
Flagged HEURISTIC in the code: equal weights, μ known exactly. User: "keep it simple, go with the ranks for now".

Check (`~/scratch_talent_diag/draft_check.py`, 100 drafts, 6,000 rookies; best lineup, random contracts):

| Spearman with pick number | new | old (draft_value) | data (drafted 2006+, n = 612) |
|---|---|---|---|
| μ | −0.70 (true) | −0.84 | −0.04 (filtered, final belief) |
| Entry age | +0.68 | +0.18 | +0.54 |
| θ at entry | −0.44 (true) | −0.91 | peak θ_filt −0.31, career-mean θ_filt −0.19 |

Mean entry age by pick band (1–5, 6–14, 15–30, 31–45, 46–60): env 20.1, 20.9, 21.7, 22.5, 23.5. The data have 20.6,
21.2, 21.8, then 22.9 for picks 31–60. The age gradient now matches; the old board had almost none.
The talent columns are NOT comparable as they stand: the env uses true μ/θ, while the data use shrunk filtered beliefs.
Filtered μ among drafted players has SD 0.72, against a prior SD of 1.44.

**How to calibrate it later (not done):**
1. Add scouting noise and a weight:
   `score = rank(mu + e) + w * rank(-age)`, with `e ~ N(0, s²)`, or the model-based version
   `draft_value(a0 + a1(age−22) + mu_hat, mu_hat, age)` with `mu_hat = mu + e`, where only s is free.
2. Estimate (s, w) by indirect inference. Run the environment and compute, on the env's FILTERED beliefs and on the
   same sample (drafted players, beliefs after their last observed season), the statistics computed on the data:
   - Spearman(pick, filtered μ);
   - Spearman(pick, peak θ_filt);
   - Spearman(pick, age);
   - mean θ_filt by pick band.
   Then pick (s, w) so the two sets match. Compare filtered with filtered only; comparing true with filtered confounds
   shrinkage with scouting quality.
3. Caveat: in the data, high picks get minutes almost regardless of performance (Spearman(pick, career possessions)
   −0.53). That makes them better measured and longer-lived. The environment gives minutes by belief, and a rookie's
   belief is the age prior, so pick position does not affect minutes there. That channel would bias the matching,
   so restrict the data statistics to players with enough possessions, or add minutes as a matched statistic.

## 11. Session log, 2026-12-11: everything done, where it is, what is open
Nothing is committed: everything below is in the working tree on top of commit cf5ea38. Model-side results are in
STATE_SPACE_RECORD §14–17.

### 11.1 Accomplished
| # | What | Where recorded |
|---|---|---|
| 1 | Joint exit + talent estimation assessed: two-step is adequate (attenuation about 6%) | SSR §17a |
| 2 | Real RAPM tube (p10/p50/p90) and p90/p50 by season | SSR §17c |
| 3 | Simulated vs real roll-forward tube from 2006-07 (talent-rank possessions, recentred, match the data) | SSR §14 |
| 4 | Old environment's long-run state measured against the data (league too good, old players too good, two-thirds of exits were unplayed unsigned players) | §10.2 (table; those runs used random lineups, see §10.5) |
| 5 | log(poss) as a second measurement: fitted and rejected | SSR §17b |
| 6 | **Adopted model C**: split entry priors (drafted / undrafted) + player random effect μ, exact 2-D filter; exports, refits (exit model, contract table and forests), backups | SSR §15 |
| 7 | **Exit logit on the centred belief** (belief minus the season's possession-weighted mean over players who played) | SSR §15, §10.1 |
| 8 | **Elastic replacement**: Bernoulli exits; 60 draftees always enter; undrafted replacement players fill any extra exits; the lowest-belief free agents are forced out if exits < 60 | §10.1 |
| 9 | **No unsigned pool**: 15 roster slots, league = 15 × 30 = 450, free agency ends only when every roster is full; second-round rights lapse when the holder's roster is full | §10.1 |
| 10 | 2-D talent model in the environment (θ, μ, 5-column belief) and a warm start for initial veterans by one pseudo-measurement | §10.1, §10.4 |
| 11 | Warm vs cold start: identical from season 3; warm kept | §10.4 |
| 12 | Rookie ages fitted on drafted rookies only; undrafted entry ages fitted (mean right, shape rejected) | SSR §15, §16 |
| 13 | Correction: the low exit count (~55) was caused by random lineups, not the draft; the draft-size question is withdrawn | §10.5 |
| 14 | **Lineup weights fitted for 15 slots** from season-level minute shares; every option sums to 240 minutes | §10.6 |
| 15 | Season-aligned check (env season t vs data 2006-07 + t, 10-season episodes): exits, possessions and belief level match | §10.6 |
| 16 | Team-win calibration of θ: ranking good, environment's win scale about 30% too steep (β ≈ 0.77 on filtered beliefs) | SSR §16, §10.7 |
| 17 | **Draft board** = rank(μ) + rank(youth); the age gradient now matches the data | §10.8 |

### 11.2 Files
- **New code**
  - `initial_code/models/state_space_re.py` (model C, exports, entry-age samplers)
  - `initial_code/models/sim_cohort_tube.py`
  - `initial_code/models/fit_lineup_weights.py`
  - `initial_code/models/team_win_calibration.py`
- **Changed code**
  - `free_agency/`: `constants.py`, `state.py`, `utils.py`, `player_lifecycle.py`, `contracts.py`, `env_parallel.py`,
    `useful_objects/talent_model.py`
  - `training_utils/nn.py`
  - `initial_code/`: `processing/build_exit_table.py`, `processing/build_contract_table.py`,
    `models/player_exit_model.py`, `models/state_space_rating.py` (`EXPORT = False`), `models/fit_primitives.py`
    (no longer writes the rookie ages)
- **Refitted or new artefacts**
  - `samplers/talent_model/state_space_params.json`
  - `samplers/player_exit_model/*.joblib`
  - contract forests and preprocessing JSONs
  - `samplers/primitives/rookie_age_distribution.json`, `undrafted_age_distribution.json`
  - `initial_code/data/processed/theta_filtered.csv`, `exit_model_data.csv`, `contract_data_merged_cleaned.csv`
- **Results**
  - `initial_code/results/rapm_distribution/`
  - `initial_code/results/team_win_calibration/`
  - `initial_code/results/lineup_weights.json`
- **Backups** of the RAPM-only versions: listed in SSR §15. The old rookie ages are in
  `rookie_age_distribution_all_first_seasons_backup.json`.
- **Scratch diagnostics** (outside the repo) in `~/scratch_talent_diag/`:
  - `steady_state_random.py` (args: n_eps seed out warm|cold random|best n_seasons)
  - `analyse_ss.py`, `compare_warm_cold.py`, `smoke_new_env.py`, `draft_check.py`
  - outputs `ss_*_out/`

### 11.3 Pending decisions (user)
- Game-model scale β (about 0.77 instead of 1, and possibly home court): "don't do it for now" (§10.7).
- Draft board calibration: scouting noise and age weight, by indirect inference on filtered beliefs (§10.8).
- Undrafted entry ages: keep the lognormal, or switch to the empirical distribution (SSR §16).

### 11.4 Known gaps and loose ends (not requested yet)
- **Minutes follow belief too closely**: corr(belief, poss) 0.78–0.85 in the env vs 0.49 in the data. The exit logit's
  centring mean is about 0.35 too high (§10.6).
- **The league gets younger**: −0.9 years over 10 seasons. Undrafted entry is about half the data's (§10.6).
- **Slight level drift**: about +0.1 over 10 seasons, while the data drift down about 0.2 (§10.6).
- `initial_code/models/sim_cohort_tube.py` is BROKEN: it was written for the old 1-D talent_model API.
- `eval_scripts/` may assume 10 slots or the old `pick_retirees` signature. Legacy `env.py` and `free_agency/tests/`
  are outdated.
- OOS and calibration checks for model C were not run (SSR §15).
- **No training run on the new environment yet.** Old checkpoints no longer load: the observation changed.

### 11.5 Initial endowment: 10 players per team in expectation (2026-12-11, user request)
- `LeagueConfig.initial_players_per_team = 10`, used by `state.pick_initial_players`; it was `players_per_team // 2` = 7.
  - 300 players are drawn, still skewed toward low row indices (alpha = 0.3), and spread over teams multinomially.
  - The draw is rerolled if a team would exceed 15.
- The free-agent market size is now its own field, `free_agent_market_size = 240`, kept at its old value, so the
  action space (9,600 free-agency actions) and the network are unchanged. Before, it was tied to the endowment.
- Check, 200 resets: mean 10.00 per team (exact: the total is fixed at 300), SD 2.73, min 1, max 15. Smoke test passed.
- As before, the multinomial can leave a team with very few players at the start (min 1 in 200 resets). A
  deterministic 10 per team would remove that spread; not done.

### 11.6 Draft crash fixed with a 30-player unsigned pool (2026-12-11, user decision)
- **Crash** (job 22455349, first greedy evaluation episode): `churn_player_pool` asserts "not enough free agents to make
  room for the draft".
  - With every player signed, a season with fewer than 60 exits and few expiring contracts leaves too few free agents
    to force out.
  - Reproduced with the old 7-player start plus always-longest contracts: 25 of 120 episodes crashed, mostly at the
    end of season 0. With uniform actions, or with the 10-player start: 0 of 120.
  - Stress test: `~/scratch_talent_diag/stress_env.py <uniform|long|short> <n_eps> <seed> [initial players]`.
- **Fix**: `LeagueConfig.unsigned_headroom = 30`, so `n_players` = 450 + 30 = 480. Free agency still ends only when
  every roster holds 15, so at least 30 players are unsigned at every season end. The draft fails only if exits < 30,
  about 5 SD below the mean, and the assertion stays as a guard.
- **HEURISTIC** (user decision): `utils.exit_risk` scores unsigned players with `collapse_years = 1`. The exit model
  was fit only on players who played, so this is an extrapolation.
- Checks:
  - smoke test: 480 players, 450 signed, 30 unsigned;
  - longest contracts with the 7- and 10-player starts: 0 crashes in 60 episodes;
  - 10-season best-lineup comparison (`ss_head30_out`) against 450 players without headroom:

| | 480 (headroom) | 450 (before) | data |
|---|---|---|---|
| Belief of players who played, q10/q50/q90, SD | −2.17 / −0.33 / 2.57, 1.87 | −2.20 / −0.37 / 2.54, 1.88 | |
| Mean belief, players who played | −0.05 → 0.00 | −0.09 → 0.00 | 0.04, then −0.07 to −0.19 |
| Exits a season (of which unsigned) | 80–88 (about 12) | 66–74 | 53–84 |
| Undrafted entrants a season | 20–28 | 7–14 | about 23 |
| Mean age, players who played | 27.1 → 26.2 | 27.0 → 26.1 | 26.9–27.2 |

  - The distribution of players who played is unchanged.
  - Exits among players who played stay at about 70; the unsigned pool adds about 12 exits.
  - Undrafted entry now matches the data. The young-league drift remains.
- **Startup "CRITICAL ERROR, action 96xx"**: one per job, before iteration 0. Most likely RLlib's environment check
  stepping with `action_space.sample()`, which ignores the mask. The stress tests found no mask mismatch and no
  illegal action in 600+ episodes. Harmless; `disable_env_checking=True` would silence it (not done).
- **Episode length** cannot diverge: every free-agency round signs at least one player. A team below 15 cannot pass
  while a minimum contract is legal, and the highest bid always wins. The worst case (all teams bidding on one player)
  is about one round per open spot. In the earlier run (22383147), length rose from 100 to about 150 and levelled off.
- **Training restarted**:
  - 22455395 cancelled;
  - 22456596 failed at once because the conda env was not on PATH (submitted from a shell without it);
  - 22456608 is running, submitted with `sbatch --export=ALL,PATH=<rl_thesis>/bin:$PATH run_training.sh`. Its first
    greedy evaluation passed, and episodes are about 143 steps.

## 12. Talent model back to B (σ_μ² = 0); exit model refitted (2026-12-13)
Details and numbers: STATE_SPACE_RECORD §18.
- **What changed:** `samplers/talent_model/state_space_params.json` is now model B (split entry priors, smu2 = 0). No env
  code changed: with smu2 = 0, MU is 0 for every player, and the (θ, μ) belief reduces to the scalar filter.
- **Refitted on B:** the exit model (θ_c specification) and both contract forests. The C versions are kept in
  `*backup_model_c*`.
- **Draft board:** `draft_value` still runs `mean_step(θ, μ, age)`. With μ = 0 it is the expected θ path under B:
  reversion toward the common mean, with no permanent level.
- **Smoke test** (parallel env, random actions, 5 seasons; script in `~/claude_scratch/exit_B/smoke.py`):
  - 450 players played each season;
  - mean exit risk among players who played: 0.16–0.18 (data 0.157);
  - about 85 expected exits a season (real count about 85);
  - max |MU| = 0.
- **Known broken:** the legacy AEC `free_agency/env.py` (and `run_test_season.py`): `make_action_mask` signature
  mismatch. `models/sim_cohort_tube.py` still uses the pre-μ talent-model API and the uncentred exit θ.
- **Pending (user):** whether the exit model uses the league-rank predictor (`theta_pct`). It adds nothing out of
  sample (STATE_SPACE_RECORD §18).
- **Update (same day): the exit model now uses this season's possessions** (user decision; the exit model only).
  `exit_risk` passes SEASON_POSS, and `ExitFeatureBuilder` adds poss = possessions / 1000. Lineup choices now move
  exit risk: benching a player raises it.
  - Smoke test (random actions):
    - mean risk among players who played 0.115–0.130 (data 0.157);
    - 71–79 expected exits a season (was about 85);
    - the 30-player unsigned pool (0 possessions) is now scored at about 0.69.
  - The lower played-player risk comes from the env having no very short seasons (lowest slot 349 possessions; data
    p5 79).
- **Exits by talent rank** (10 episodes × 10 seasons, random actions; `~/claude_scratch/exit_B/rank_exits.py`; real
  data from model B's θ_filt, 2006-07 to 2016-17):

  | Rank | Sim exit rate (true θ) | Real exit rate |
  |---|---|---|
  | 1–30 | 0.036 | 0.003 (1 of 330: Yao Ming, injury) |
  | 31–60 | 0.047 | 0.018 |
  | 61–150 | 0.078 | 0.071 |
  | 151–300 | 0.124 | 0.193 |
  | 301–450 | 0.235 | 0.211 |

  The sim's top-30 exit rate is about 12 times the real one. By possessions:
  - Top-30 players with 3,000+ possessions exit at 0.005, close to the data.
  - 64 of 107 top-30 exits are players unsigned all season (0 possessions, exit rate 0.67).
  - Random actions leave stars unsigned far more often than a trained policy should, so 0.036 is an upper bound.
- **Decision (user, 2026-12-13): option 3. Unsigned players are scored with possessions = 0, with no special rule.**
  Modelling assumption: a player no team signs for a whole season has very likely left the league. Alternatives
  considered and not adopted:
  1. score unsigned players at their previous season's possessions;
  2. give the unsigned pool its own exit rule.

  To revisit if trained policies leave stars unsigned: compare the top-30 exit rate in an eval rollout with the
  real 0.003.

## 13. Contract lengths and re-signing (2026-12-13)
**Diagnosis** (eval rollout, 300 episodes, trained policy; real data 2012–18, team codes from `all_rapm_entries.csv`):

| | Sim | Real |
|---|---|---|
| New free-agent contracts at 4–5 years | 87% | 16% |
| Mean length: minimum deals / max deals | 4.1 / 4.0 | 2.1 / 3.9–4.5 |
| Expiring top-30 player re-signs | 1% | 64% |
| Expiring rank 301+ player re-signs | 15% | 28% |

**Causes:**
- offers are ranked by salary × length, so the maximum length is the cheapest way to win a player;
- length has no cost: an exit or cut removes the salary (no dead money);
- the Bird holder bids in the same simultaneous round as everyone else, and the policy ignores the rights;
- rookie deals lead straight into unrestricted free agency.

**Decisions (user):**
- **Keep the salary × length ranking.**
- **Minimum-salary contracts last at most 2 years** (NBA minimum exception). `LeagueConfig.min_salary_max_length = 2`,
  enforced in the mask and in `submit_offer`. Masked random check, 3 seasons: 224 minimum deals, all 1–2 years.
  Other contracts are unchanged (up to 5 with Bird rights).
- **Bird holders may match (design B: a separate matching step).**
  - *Offer sheet.* In `resolve_offers`, when a rival's winning offer is for a player whose Bird rights another team
    holds, the player is not signed. He stays a free agent, `state.sheet_team[pid]` = the rival, and the sheet's
    terms sit in his CONTRACT_LEN / SALARY. Those columns are 0 for every other free agent, so the market rows show
    the sheet to everyone, and the holder also sees its "I hold rights" flag. The observation shape is unchanged.
  - *Matching step.* While any sheet is pending, the next env step is a matching step (`resolve_matches`). The
    phase stays free agency. The mask (`make_action_mask_matching`) lets a holder pick only "that player at the
    sheet's exact salary and length" (= match, signs him to the holder; Bird rights allow going over the cap) or
    pass (= decline all its remaining sheets; those players sign with the rivals at the sheet's terms). Every other
    team may only pass.
  - *More than one sheet.* A match settles one sheet. Further matching steps follow until no sheets remain, so the
    holder never loses a signing round. Free agency cannot end while sheets are pending.
  - *Roster room.* A holder may match only if its roster has room after counting the sheets it holds as a rival.
    Without this rule, a team that was both holder and rival overflowed its roster in the first test.
  - *Edge rule.* Sheets on players outside the visible market slots are declined.
  - *Test* (masked random actions, 4 seasons, invariants checked every step: rosters ≤ 15, payroll = sum of
    salaries, no pending sheet or free agent with leftover terms once free agency ends): passes.
    - 261 sheets: 96 matched, 165 declined, in 43 matching steps;
    - 121 Bird players re-signed by the holder outbidding everyone.
  - The policy must be retrained: the market rules and the meaning of the CONTRACT_LEN / SALARY channels for free
    agents changed.
- **Minimum deals over 2 years at reset.** The initial endowment still has some salary-1 contracts of 3 or more years
  (39 at reset), drawn from the real-data samplers. Its salary-1 bucket is "up to ~3% of the cap", not strictly the
  minimum, so these were left as they are.
- **Matching restricted to first-round rookie deals (user decision, 2026-12-14).** The first version let any Bird
  holder match any player, which merged two NBA rights:
  - restricted free agency (matching), which applies only to players finishing a first-round rookie-scale deal or
    with ≤3 seasons of experience;
  - Bird rights (going over the cap to re-sign), which do not include matching.

  Now `state.rfa_eligible` is set when a first-round pick gets his rookie contract (`assign_rookie_draft`). It is
  cleared when he signs any contract, is cut, ends a free agency unsigned, or his row is reused for a new player.
  Offer sheets are created only for flagged players. Veterans are unrestricted: their Bird holder keeps only the
  cap exemption and the 5-year contract.
  - HEURISTIC: players in the initial league start unflagged, because the endowment does not record which
    contracts are rookie deals. The first offer sheets therefore appear from season 4, when the first in-env draft
    class's deals expire.
  - Not modelled: restricted free agency for other players with ≤3 seasons of experience (the env has no
    experience counter), and the 3-season tenure requirement for Bird rights.
  - Test (masked random actions, 7 seasons, same invariants as above): passes. 37 offer sheets, all on flagged
    players (10 matched, 27 declined). 120 players flagged at a time (30 first-round picks × 4 rookie years).
  - The checkpoint from job 22526712 (`saves_26_12_14_bird_match_min2`) was trained with matching on every Bird
    player. It does not reflect the final rule; retrain.
- **Restricted-free-agent flag observed; persistent player id added (user decision, 2026-12-14).**
  - Two new player columns in `constants.py`:
    - `RFA_ELIGIBLE` = 16: observed by the agents, network channel with scaling (0, 1). It replaces the
      `state.rfa_eligible` array, so there is a single source of truth.
    - `PLAYER_UID` = 17: NOT observed, excluded from `OBS_PLAYER_COLS`.
  - Player rows now have 11 observed columns (was 10). Old checkpoints no longer load.
  - Ids: `state.assign_uids` gives fresh ids from the counter `state.next_uid` whenever rows are filled with new
    people (`new_league_state`, `churn_player_pool`). Ids are unique within an episode and never reused, although
    rows are.
  - `eval_scripts/rollout.py` logs `uid` and `rfa`. `plot_contracts.py` links a person's seasons by `uid` when the
    column exists, and falls back to the old row/age/draft-pick heuristic for older rollouts. This fixes the
    undrafted mislinks of code-review finding #5 for new rollouts.
  - Why the policy gets no id: under model B the belief mean and variance plus age are a sufficient statistic for
    future talent, so a label adds nothing a player's observed row does not already carry.
  - Test (masked random actions, 7 seasons, seed 2): passes.
    - Matching invariants as above: 29 offer sheets, all on flagged players.
    - Ids unique among current players and never reused: 902 handed out.
    - The flag is set only on first-round picks and appears in the observations (815 flagged rows seen).
    - Observation widths match the declared spaces.
    - Forward pass of `FreeAgencyMaskedModel` on 45 real observations: finite on all legal actions.

## 14. Incumbent wins ties; policy conditioned on structural parameters (2026-12-15)
**Incumbent tiebreak (user decision).** In `resolve_offers` the offers are still ranked by salary × length. Among
offers of equal value the team holding the player's Bird rights now wins, even with different terms (e.g. (10, 2)
beats (5, 4)). Other ties are still random. For a restricted free agent, a tie won by the holder signs him directly, with no offer sheet.
- Tests: `free_agency/tests/test_contracts.py`, `test_incumbent_*` (40 cases pass).
- Caveat: the rule matters only when the holder bids. The trained policy rarely bid on its own Bird players
  (bird-rule diagnosis).
- Note: the older tests in `test_contracts.py` and `test_free_agency_mask.py` use outdated signatures
  (`LeagueState(...)`, `make_action_mask` with 4 arguments) and do not run. Not fixed.

**Structural parameters observed.**
- `FreeAgencyEnv(observe_params=True)` adds `"structural_params"` = [kappa_wins, playoff_bonus,
  tax_multiplier] (real units). Off by default, so old training scripts and checkpoints are unchanged.
- Use with `persist_params=False`: a new draw from `draw_new_parameters` at every reset, constant within an episode.
- Fix: `reset` drew the parameters *after* building the first observations. It now draws them before.
- Network: `training_utils/nn.py`, `FreeAgencyParamModel` (subclass of `FreeAgencyMaskedModel`).
  - The three scaled parameters are concatenated to the trunk input, so they reach the scorer, the pass/lineup
    head and the value head through t.
  - Why the trunk and not a separate encoder: it is three numbers, and the trunk's first layer is already a learned
    map. If the policy ignores them, a small encoder is the next thing to try.
- **Tax prior narrowed (user decision, 2026-12-15):** tax_multiplier ~ lognormal(median 1, σ = 0.5), 95% in
  [0.38, 2.7]; P(< 0.35) ≈ 1.8%, P(> 2) ≈ 8.3%. Was σ = 1 ([0.14, 7]). Symmetric in ratios: ×2 and ÷2 equally likely.
  Considered and not adopted: uniform(0.01, 2) (too much mass near 0); log-uniform (bounds either miss 0.35 or are
  too wide); median 0.75, σ = 0.4 (fits "0.35 covered, 2 rare" better but drops the 50/50 split around 1).
- **κ prior changed (user decision, 2026-12-15):** kappa_wins is log-uniform on [0.25, 12] (was lognormal(0, 1)).
  P(κ < 1) = 36%. Above κ ≈ 6 the win term is tiny next to the playoff bonus (at κ = 12 a .740 team earns 0.03 from
  wins), so κ in [6, 12] is likely hard to tell apart and may trade off with the playoff bonus at estimation.
- **FLAG (scaling tied to the priors):** (log(kappa_wins) − 0.549) / 1.117 (log-uniform on [0.25, 12]); log(tax_multiplier) / 0.5;
  (playoff_bonus − 1.5) / 0.87, since it is Uniform(0, 3). If the priors in `parameters.py` change, change
  `scale_structural_params` too.
- Training: `train_param.py` / `run_training_param.sh`.
  - Checkpoints: `rllib_checkpoints/saves_param`. Eval CSV: `free_agency_env_win_pct_param.csv`.
  - The periodic evaluation runs at the fixed default `ParameterHolder()`, still observed, so iterations stay
    comparable.
  - `evaluate_and_log_policy` has a new `env_kwargs` argument.
- Check (masked random actions, 3 episodes × 2 seasons; `~/claude_scratch/param_obs/check.py`):
  - the parameters are constant in every observation within an episode and redrawn across resets;
  - observation shapes match the spaces;
  - forward pass finite on legal actions;
  - the value output changes when only the parameters change.
- Open point to watch: the reward scale changes more than 10× across draws (playoff bonus 0–3, tax 0.14–7).
  Watch `vf_loss` and explained variance. If they are poor, narrow the priors.

## 15. Box-Cox reward and new priors (2026-12-17, user decisions)
**Reward:** win term = ((2w)^κ − 1) / (2κ) (`utils.reward_func`), plus the playoff bonus, minus tax_multiplier × the
NBA luxury tax ($100M). Was w^κ.
- The win term is 0 with slope 1 at w = .500 for every κ. That fixes the reward's scale: one unit = one unit of
  win pct at the .500 margin, and one win = 1/82. So the scale stays identified with three free parameters.
- κ sets only curvature: the marginal ratio is (w₂/w₁)^(κ−1). κ = 1 gives w − 0.5, κ → 0 gives log(2w)/2 (handled
  with expm1). κ < 0 is a concave owner who wants to avoid being bad; it no longer means rewarding losses.
- Why: under w^κ the win term vanished at high κ (a .740 team earned 0.03 at κ = 12), and the units of the bonus
  and tax varied with κ.
- Reading: a bonus b is worth 82·b wins to a .500 team. At multiplier 1, $10M of tax ≈ 8 wins at .500.
- Win term at .26 / .74: κ = −2: −0.67 / 0.14; κ = 1: −0.24 / 0.24; κ = 2.5: −0.16 / 0.33; κ = 4: −0.12 / 0.47.

**GUARD:** win pct is floored at 1/82 in `reward_func`. This does not fully protect very negative κ: at κ = −4 a
1-win season gives about −350,000. P(κ < −4) ≈ 0.04%, and needs a near-winless season too. Untruncated by user
decision; revisit if episode returns show outliers.

**Priors** (`draw_new_parameters`):
- κ ~ N(1, sd 1.5), untruncated: 95% in [−1.9, 3.9], P(κ < −2) = 2.3%.
- playoff_bonus ~ Beta(1, 2): mean 0.33 (27 wins), 95% in [0.01, 0.84].
- tax_multiplier ~ lognormal(0, 0.5).

**Defaults** (`ParameterHolder()`, the prior centres): κ = 1, bonus 0.33, tax 1. Used by fixed-parameter runs and
by the periodic evaluation in `train_param.py`. Eval scripts that cite the old defaults (κ 4, bonus 0.2, tax 0.4),
such as `eval_head_to_head.py`, now run at the new ones.

**Network scaling** (`scale_structural_params`): (κ − 1)/1.5; (b − 1/3)/0.236; log(tax)/0.5. Each is mean 0, sd 1
under its prior (checked on 50,000 draws).

**Sim-study ground truth** (`sim_study/params_ground_truth.py`): κ = 2.5, bonus 0.15 (12 wins), tax 0.4. Was 6 / 0.5 / 0.7.

**Runs** (2026-12-17):
- 22652996: `train_param.py`. The earlier 20 h param run was on the old reward; its checkpoint was copied to
  `saves_param_26_12_17_power_reward`.
- 22652997: `sim_study/train_ground_truth.py`. The old ground-truth checkpoint was copied to
  `ground_truth_checkpoints/saves_26_12_15_power_reward`.
- `rllib_checkpoints/saves` (normal run 22597920, old reward, finished at its 20 h limit) is now stale.

## 16. Draft lottery: the old system now draws 3 picks (2026-12-17, user decision)
- `season_sim.draft_lottery` drew 4 lottery picks for both systems. With the "old" weights (250, 199, …, 5) that
  made a mix of the two: the worst team fell to 5th 22% of the time, which the 1994–2018 rules did not allow.
- Now "old" draws 3 picks and "curr" draws 4. Worst team's odds for picks 1–4 under "old" (200,000 draws):
  25.1 / 21.5 / 17.7 / 35.8%, against the published 25.0 / 21.5 / 17.8 / 35.7. "curr" matches the 2019 table.
- Renormalising after each draw is correct for both: it is the NBA's rule of redrawing combinations that belong to
  a team already drawn.
- **"old" stays the env default**, which matches the 2006–2018 data period.
- Not modelled: the NBA splits lottery combinations between teams tied in the standings. Here ties are broken at
  random before the lottery.
- Every run before this used the mixed lottery. Restarted runs on the fix: 22653179 (`train_param.py`) and
  22653180 (ground truth), which replace 22652996 and 22652997. Those were cancelled after about 20 iterations
  and their checkpoints overwritten.
