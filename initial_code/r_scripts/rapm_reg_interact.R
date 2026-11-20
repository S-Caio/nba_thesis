# ============================================================
# 0. Libraries and settings
# ============================================================

library(data.table)
library(ggplot2)
library(cmdstanr)
library(posterior)
library(bayesplot)
library(stringr)

options(bitmapType = "cairo")

set.seed(1234)

output_dir <- "nba_thesis/initial_code/results_rapm_reg"
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

# ============================================================
# 1. Load and prepare data
# ============================================================

lag_dt <- fread(
    "nba_thesis/initial_code/processed_data/lagged_ratings.csv"
)

# Season start years. Example: "2015-16" becomes 2015.
lag_dt[, season_year := as.integer(substr(season, 1, 4))]
lag_dt[, target_year := as.integer(substr(season_afterwards, 1, 4))]

stopifnot(
    !anyNA(lag_dt$season_year),
    !anyNA(lag_dt$target_year),
    !anyNA(lag_dt$rapm_next),
    !anyNA(lag_dt$rapm_lag),
    all(is.finite(lag_dt$rapm_next)),
    all(is.finite(lag_dt$rapm_lag))
)

# ------------------------------------------------------------
# 1a. Draft slot
# ------------------------------------------------------------
# The draft effect is a random walk over actual pick numbers
# (1..draft_n). Undrafted players get draft_id = 1 (any valid
# index) and drafted = 0, so the Stan model switches the draft
# effect off for them. They get their own intercept shift via
# the `undrafted` column in X.

lag_dt[, draft_position := trimws(as.character(draft_position))]
lag_dt[, pick := suppressWarnings(as.integer(draft_position))]

# Anything that is neither a pick number nor a recognised
# "undrafted" label is a data problem, not an undrafted player.
bad_draft <- lag_dt[
    !(is.na(draft_position) | draft_position %in% c("", "Undrafted", "NA"))
    & is.na(pick)
]
if (nrow(bad_draft) > 0) {
    print(unique(bad_draft$draft_position))
    stop("Unparseable draft_position values found.")
}

lag_dt[, drafted   := as.integer(!is.na(pick))]
lag_dt[, undrafted := 1L - drafted]
lag_dt[, draft_id  := fifelse(drafted == 1L, pick, 1L)]

stopifnot(
    !anyNA(lag_dt$draft_id),
    all(lag_dt$draft_id >= 1L)
)

# Number of slots on the walk. 60 for the modern two-round draft.
draft_n <- max(60L, max(lag_dt$pick, na.rm = TRUE))

cat("Drafted:", sum(lag_dt$drafted),
    " Undrafted:", sum(lag_dt$undrafted), "\n")

# ------------------------------------------------------------
# 1b. Lag-2 missingness and momentum
# ------------------------------------------------------------
# Derive the indicator directly from the data so it cannot
# disagree with the NAs.

lag_dt[, missing_lag2 := as.integer(is.na(rapm_lag2))]
lag_dt[, previous_delta := rapm_lag - rapm_lag2]   # NA when lag2 missing

cat("Share with missing lag2:", round(mean(lag_dt$missing_lag2), 3), "\n")

# ============================================================
# 2. Temporal training/test split
# ============================================================

cutoff_year <- 2015

train_dt <- copy(lag_dt[target_year <= cutoff_year])
test_dt  <- copy(lag_dt[target_year >  cutoff_year])

cat("Training seasons:\n")
print(sort(unique(train_dt$season_afterwards)))
cat("\nTest seasons:\n")
print(sort(unique(test_dt$season_afterwards)))

# ------------------------------------------------------------
# 2a. Standardise using TRAINING statistics only
# ------------------------------------------------------------

mean_rapm_train <- train_dt[, mean(rapm_lag)]
sd_rapm_train   <- train_dt[, sd(rapm_lag)]

for (d in list(train_dt, test_dt)) {
    d[, rapm_lag  := (rapm_lag  - mean_rapm_train) / sd_rapm_train]
    d[, rapm_next := (rapm_next - mean_rapm_train) / sd_rapm_train]
}

mean_delta_train <- train_dt[, mean(previous_delta, na.rm = TRUE)]
sd_delta_train   <- train_dt[, sd(previous_delta,   na.rm = TRUE)]

for (d in list(train_dt, test_dt)) {
    d[, previous_delta := (previous_delta - mean_delta_train) / sd_delta_train]
    # Fill AFTER standardising, so 0 is the average momentum.
    # missing_lag2 carries the "no history" information.
    d[, previous_delta := nafill(previous_delta, type = "const", fill = 0)]
}

stopifnot(
    !anyNA(train_dt$previous_delta),
    !anyNA(test_dt$previous_delta)
)

# ============================================================
# 3. Restrict test set to players seen in training
# ============================================================

training_players <- unique(as.character(train_dt$player))

test_eval <- copy(
    test_dt[as.character(player) %in% training_players]
)

cat("Test observations:", nrow(test_dt), "\n")
cat("Evaluated observations:", nrow(test_eval), "\n")
cat("Excluded observations:", nrow(test_dt) - nrow(test_eval), "\n")

# All training observations are retained. The exclusion only
# applies to the test data, because new players have no
# estimated player effect.

# ============================================================
# 4. Construct consistent age and player IDs
# ============================================================

# Age levels form a CONTIGUOUS range, so the random walk steps
# are one year apart even if some ages never occur in the data.
# Built from the full dataset so test-only ages are covered.

stopifnot(all(lag_dt$age_next == round(lag_dt$age_next)))

age_min    <- as.integer(min(lag_dt$age_next))
age_max    <- as.integer(max(lag_dt$age_next))
age_levels <- age_min:age_max
age_n      <- length(age_levels)

train_dt[,  age_id := as.integer(age_next) - age_min + 1L]
test_eval[, age_id := as.integer(age_next) - age_min + 1L]

# Player IDs from training players only.
player_levels <- sort(unique(as.character(train_dt$player)))

train_dt[,  player_id := match(as.character(player), player_levels)]
test_eval[, player_id := match(as.character(player), player_levels)]

player_n <- length(player_levels)

stopifnot(
    !anyNA(train_dt$player_id),
    !anyNA(test_eval$player_id),
    !anyNA(train_dt$age_id),
    !anyNA(test_eval$age_id),
    all(train_dt$draft_id  <= draft_n),
    all(test_eval$draft_id <= draft_n)
)

cat("\nNumber of training players:", player_n, "\n")
cat("Number of age categories:", age_n, "\n")
cat("Number of draft slots:", draft_n, "\n")

# ============================================================
# 5. Prepare Stan data
# ============================================================

# Fixed effects. Age and draft slot are handled by the random
# walks, so they are NOT in X. missing_lag2 stays in X (main
# effect) and is also passed separately as miss_lag2, which
# scales the draft effect inside Stan.
x_cols <- c("rapm_lag", "previous_delta", "missing_lag2", "undrafted")
P <- length(x_cols)

make_stan_data <- function(train, test = NULL) {

    if (is.null(test)) {
        test <- train[0]
    }

    X_train <- as.matrix(train[, ..x_cols])
    X_test  <- as.matrix(test[,  ..x_cols])

    list(
        N         = nrow(train),
        rapm_next = as.array(train$rapm_next),

        age_n     = age_n,
        age_id    = as.array(train$age_id),

        player_n  = player_n,
        player_id = as.array(train$player_id),

        draft_n   = draft_n,
        draft_id  = as.array(train$draft_id),
        drafted   = as.array(as.numeric(train$drafted)),
        miss_lag2 = as.array(as.numeric(train$missing_lag2)),

        P = P,
        X = X_train,

        N_test         = nrow(test),
        age_id_test    = as.array(test$age_id),
        player_id_test = as.array(test$player_id),
        draft_id_test  = as.array(test$draft_id),
        drafted_test   = as.array(as.numeric(test$drafted)),
        miss_lag2_test = as.array(as.numeric(test$missing_lag2)),
        X_test         = X_test
    )
}

validation_data <- make_stan_data(train_dt, test_eval)

# Quick sanity checks before sampling
stopifnot(
    ncol(validation_data$X) == P,
    nrow(validation_data$X) == validation_data$N,
    all(validation_data$draft_id >= 1L),
    all(validation_data$draft_id <= validation_data$draft_n)
)
print(colMeans(validation_data$X))   # standardised columns should be ~0

# ============================================================
# 6. Compile and fit validation model
# ============================================================

model_rapm <- cmdstan_model(
    stan_file =
        "nba_thesis/initial_code/stan_scripts/rapm_evolve_interactions.stan"
)

fit_validation <- model_rapm$sample(
    data = validation_data,
    seed = 8945,
    chains = 4,
    parallel_chains = 4,
    iter_warmup = 1000,
    iter_sampling = 1000,
    refresh = 200
)

print(fit_validation$summary(
    variables = c("alpha", "beta", "delta_draft",
                  "gamma_age_scale", "gamma_player_scale",
                  "gamma_draft_scale", "sigma_rapm")
))


lp_test_draws <- as_draws_matrix(
    fit_validation$draws("lp_test")
)

yrep_test_draws <- as_draws_matrix(
    fit_validation$draws("rapm_test_rep")
)

# Posterior expected RAPM.

predictions <- copy(test_eval)

predictions[, predicted :=
    colMeans(lp_test_draws)]

# Posterior uncertainty in expected RAPM.

predictions[, lower :=
    apply(lp_test_draws, 2, quantile, probs = 0.025)]

predictions[, upper :=
    apply(lp_test_draws, 2, quantile, probs = 0.975)]

# Posterior predictive intervals, including residual noise.

predictions[, pred_lower :=
    apply(yrep_test_draws, 2, quantile, probs = 0.025)]

predictions[, pred_upper :=
    apply(yrep_test_draws, 2, quantile, probs = 0.975)]

predictions[, residual :=
    rapm_next - predicted]

predictions[, abs_error :=
    abs(residual)]

predictions[, sq_error :=
    residual^2]

# ============================================================
# 8. Evaluation metrics
# ============================================================

evaluation_metrics <- predictions[
    ,
    .(
        n = .N,
        RMSE = sqrt(mean(sq_error)),
        MAE = mean(abs_error),
        Bias = mean(residual),
        Coverage_95 = mean(
            rapm_next >= pred_lower &
            rapm_next <= pred_upper
        )
    ),
    by = season_afterwards
]

cat("\nOut-of-sample evaluation:\n")
print(evaluation_metrics)

# Overall metrics.

overall_metrics <- predictions[
    ,
    .(
        n = .N,
        RMSE = sqrt(mean(sq_error)),
        MAE = mean(abs_error),
        Bias = mean(residual),
        Coverage_95 = mean(
            rapm_next >= pred_lower &
            rapm_next <= pred_upper
        )
    )
]

cat("\nOverall evaluation:\n")
print(overall_metrics)

fwrite(
    evaluation_metrics,
    file.path(output_dir, "evaluation_metrics.csv")
)

# ============================================================
# 9. Observed vs predicted RAPM
# ============================================================
p_scatter <- ggplot(
  predictions,
  aes(x = predicted, y = rapm_next)
) +
  geom_errorbarh(
    aes(xmin = pred_lower, xmax = pred_upper),
    height = 0,
    color = "steelblue",
    alpha = 0.5,
    linewidth = 0.6
  ) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    color = "red"
  ) +
  geom_point(alpha = 0.7, size = 1.5) +
#   facet_wrap(~season_afterwards) +
  labs(
    title = "Out-of-sample RAPM predictions",
    subtitle = "Horizontal bars: 95% posterior predictive intervals; red line: perfect prediction",
    x = "Predicted RAPM",
    y = "Observed RAPM"
  ) +
  theme_bw()

print(p_scatter)

ggsave(
    file.path(output_dir, "observed_vs_predicted_interact.pdf"),
    p_scatter,
    width = 10,
    height = 6
)

# ============================================================
# 10. Residual plots
# ============================================================

p_residual <- ggplot(
    predictions,
    aes(x = predicted, y = residual)
) +
    geom_hline(
        yintercept = 0,
        linetype = "dashed"
    ) +
    geom_point(alpha = 0.4) +
    geom_smooth(method = "loess", se = TRUE) +
    # facet_wrap(~season_afterwards) +
    labs(
        title = "Out-of-sample prediction residuals",
        x = "Predicted RAPM",
        y = "Observed - predicted RAPM"
    ) +
    theme_bw()

print(p_residual)

ggsave(
    file.path(output_dir, "residuals_interact.pdf"),
    p_residual,
    width = 10,
    height = 6
)

# ============================================================
# 11. Calibration by predicted RAPM
# ============================================================

predictions[, bin :=
    frank(predicted, ties.method = "first")]

predictions[, bin :=
    ceiling(bin / .N * 10),
    by = season_afterwards]

calibration <- predictions[
    ,
    .(
        mean_predicted = mean(predicted),
        mean_observed = mean(rapm_next),
        mean_residual = mean(residual),
        sd_residual = sd(residual),
        n = .N
    ),
    by = .(season_afterwards, bin)
]

p_calibration <- ggplot(
    calibration,
    aes(x = mean_predicted, y = mean_observed)
) +
    geom_abline(
        intercept = 0,
        slope = 1,
        linetype = "dashed",
        color = "red"
    ) +
    geom_point(size = 2) +
    geom_line() +
    facet_wrap(~season_afterwards) +
    labs(
        title = "Prediction calibration",
        x = "Mean predicted RAPM",
        y = "Mean observed RAPM"
    ) +
    theme_bw()

print(p_calibration)

ggsave(
    file.path(output_dir, "calibration_interact.pdf"),
    p_calibration,
    width = 10,
    height = 6
)

# ============================================================
# 12. Compare observed and predictive distributions
# ============================================================

# Draw a subset of posterior predictive simulations.

n_draws <- min(200, nrow(yrep_test_draws))

selected_draws <- sample(
    seq_len(nrow(yrep_test_draws)),
    n_draws
)

yrep_sample <- yrep_test_draws[selected_draws, , drop = FALSE]

rep_dt <- data.table(
    season_afterwards = rep(
        predictions$season_afterwards,
        times = n_draws
    ),
    rapm = as.vector(t(yrep_sample)),
    source = "Posterior predictive"
)

observed_dt <- data.table(
    season_afterwards = predictions$season_afterwards,
    rapm = predictions$rapm_next,
    source = "Observed"
)

distribution_dt <- rbind(
    rep_dt,
    observed_dt
)

p_distribution <- ggplot(
    distribution_dt,
    aes(x = rapm, color = source, fill = source)
) +
    geom_density(alpha = 0.2) +
    facet_wrap(~season_afterwards, scales = "free") +
    labs(
        title = "Observed vs posterior predictive RAPM distributions",
        x = "RAPM",
        y = "Density"
    ) +
    theme_bw()

print(p_distribution)

ggsave(
    file.path(output_dir, "rapm_distributions_interact.pdf"),
    p_distribution,
    width = 10,
    height = 6
)

# Give each posterior draw its own identifier
rep_dt <- data.table(
    season_afterwards = rep(
        predictions$season_afterwards,
        times = n_draws
    ),
    rapm = as.vector(t(yrep_sample)),
    draw = rep(
        seq_len(n_draws),
        each = nrow(predictions)
    )
)

# Plot individual posterior predictive distributions
p_distribution_draws <- ggplot() +
    geom_density(
        data = rep_dt,
        aes(
            x = rapm,
            group = draw
        ),
        color = "grey",
        alpha = 0.01,
        linewidth = 0.15
    ) +
    geom_density(
        data = observed_dt,
        aes(x = rapm),
        color = "red",
        linewidth = 1.2
    ) +
    facet_wrap(
        ~season_afterwards,
        # scales = "free"
    ) +
    labs(
        title = "Posterior predictive RAPM distributions",
        subtitle = "Grey = posterior predictive draws; red = observed RAPM",
        x = "RAPM",
        y = "Density"
    ) +
    theme_bw()

print(p_distribution_draws)

ggsave(
    file.path(output_dir, "rapm_distributions_individual_draws_interact.pdf"),
    p_distribution_draws,
    width = 10,
    height = 6
)


# ============================================================
# 12b. New players: 2015-16 rookies (target 2016-17) and
#      2016-17 rookies (target 2017-18)
# ============================================================

# A player's first row in lag_dt is their rookie season (lag season).
# 2015-16 rookies -> season_year 2015, target_year 2016
# 2016-17 rookies -> season_year 2016, target_year 2017
lag_dt[, first_year := min(season_year), by = player]
# Each player's first season in the full data (their rookie/lag season)
first_year_dt <- lag_dt[
    ,
    .(first_year = min(season_year)),
    by = .(player = as.character(player))
]

new_eval <- copy(test_dt)
new_eval[, player_chr := as.character(player)]
new_eval[first_year_dt, first_year := i.first_year, on = c(player_chr = "player")]

new_eval <- new_eval[
    !(player_chr %in% training_players) &
    season_year == first_year &
    season_year %in% c(2015, 2016)
]
new_eval[, age_id := match(age_next, age_levels)]

cat("New-player observations:\n")
print(new_eval[, .N, by = season_afterwards])

# Global parameter draws (same draw order across variables)
alpha_d <- as.numeric(as_draws_matrix(fit_validation$draws("alpha")))
beta_d  <- as.matrix(as_draws_matrix(fit_validation$draws("beta")))
age_d   <- as.matrix(as_draws_matrix(fit_validation$draws("gamma_age_star")))
scale_d <- as.numeric(as_draws_matrix(fit_validation$draws("gamma_player_scale")))
sigma_d <- as.numeric(as_draws_matrix(fit_validation$draws("sigma_rapm")))

S <- length(alpha_d)
M <- nrow(new_eval)
X_new <- as.matrix(new_eval[, .(rapm_lag)])

# Fixed part of the linear predictor: S x M
lp_fixed <- matrix(alpha_d, S, M) +
    age_d[, new_eval$age_id, drop = FALSE] +
    beta_d %*% t(X_new)

# One new player effect per draw and player: gamma_new ~ N(0, gamma_player_scale)
# (each new player appears in exactly one row, so independent draws are correct)
gamma_new <- matrix(rnorm(S * M, 0, rep(scale_d, times = M)), S, M)

lp_new   <- lp_fixed + gamma_new
yrep_new <- lp_new + matrix(rnorm(S * M, 0, rep(sigma_d, times = M)), S, M)

new_pred <- copy(new_eval)
new_pred[, predicted   := colMeans(lp_new)]
new_pred[, pred_lower  := apply(yrep_new, 2, quantile, probs = 0.025)]
new_pred[, pred_upper  := apply(yrep_new, 2, quantile, probs = 0.975)]
new_pred[, residual    := rapm_next - predicted]

# Naive baseline: carry the rookie-season RAPM forward unchanged
new_metrics <- new_pred[
    ,
    .(
        n = .N,
        RMSE = sqrt(mean(residual^2)),
        MAE = mean(abs(residual)),
        Bias = mean(residual),
        Coverage_95 = mean(rapm_next >= pred_lower & rapm_next <= pred_upper),
        RMSE_naive_lag = sqrt(mean((rapm_next - rapm_lag)^2)),
        RMSE_mean_only = sqrt(mean((rapm_next - mean(rapm_next))^2))
    ),
    by = season_afterwards
]

cat("\nNew-player (former rookie) out-of-sample evaluation:\n")
print(new_metrics)
fwrite(new_metrics, file.path(output_dir, "evaluation_metrics_new_players.csv"))

p_new <- ggplot(new_pred, aes(x = predicted, y = rapm_next)) +
    geom_errorbarh(aes(xmin = pred_lower, xmax = pred_upper),
                   height = 0, color = "steelblue", alpha = 0.5) +
    geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "red") +
    geom_point(alpha = 0.7) +
    facet_wrap(~season_afterwards) +
    labs(
        title = "Out-of-sample RAPM predictions: players new to the training data",
        subtitle = "Player effect drawn from N(0, gamma_player_scale); bars: 95% predictive intervals",
        x = "Predicted RAPM", y = "Observed RAPM"
    ) +
    theme_bw()

print(p_new)
ggsave(file.path(output_dir, "observed_vs_predicted_new_players.pdf"),
       p_new, width = 10, height = 6)

# ============================================================
# 13. Final model: fit on the entire dataset
# ============================================================

# Restore player IDs using the full dataset.

full_player_levels <- sort(
    unique(as.character(lag_dt$player))
)

lag_dt[, player_id :=
    match(as.character(player), full_player_levels)]

player_n <- length(full_player_levels)

# All observations are used for final estimation.

full_data <- make_stan_data(
    lag_dt,
    lag_dt[0]
)

fit_full <- model_rapm$sample(
    data = full_data,
    seed = 9474,
    chains = 4,
    parallel_chains = 4,
    iter_warmup = 1000,
    iter_sampling = 1000,
    refresh = 200
)

print(fit_full)

# ============================================================
# 14. Final posterior summaries
# ============================================================

player_effect_sigma <- as_draws_matrix(
    fit_full$draws("gamma_player_scale")
)

cat(
    "\nMean player effect scale:",
    round(mean(player_effect_sigma), 4),
    "\n"
)

age_draws <- as_draws_matrix(
    fit_full$draws("gamma_age_star")
)

age_summary <- data.table(
    age_id = seq_len(age_n),
    age = age_levels,
    mean = colMeans(age_draws),
    median = apply(age_draws, 2, median),
    sd = apply(age_draws, 2, sd),
    lower = apply(age_draws, 2, quantile, probs = 0.025),
    upper = apply(age_draws, 2, quantile, probs = 0.975)
)

p_age <- ggplot(
    age_summary,
    aes(x = age, y = mean)
) +
    geom_ribbon(
        aes(ymin = lower, ymax = upper),
        alpha = 0.2
    ) +
    geom_line() +
    geom_point() +
    geom_hline(
        yintercept = 0,
        linetype = "dashed"
    ) +
    labs(
        title = "Posterior age effects: full dataset",
        x = "Age",
        y = "Estimated RAPM effect"
    ) +
    theme_bw()

print(p_age)

ggsave(
    file.path(output_dir, "age_effects_full.pdf"),
    p_age,
    width = 8,
    height = 5
)

# Save the full model.

fit_full$save_object(
    file.path(output_dir, "rapm_full_fit.rds")
)

fwrite(
    age_summary,
    file.path(output_dir, "age_effects.csv")
)

cat("\nAll analyses completed.\n")

draws_dt <- as.data.table(
    fit_full$draws(
        variables = c(
            "alpha",
            "beta",
            "sigma_rapm",
            "gamma_player_scale",
            "gamma_age_star"
        ),
        format = "draws_df"
    )
)

# Rename gamma_age_star columns using actual ages
age_columns <- paste0(
    "gamma_age_star[",
    seq_along(age_levels),
    "]"
)

new_age_columns <- paste0("age_", age_levels)

setnames(
    draws_dt,
    old = age_columns,
    new = new_age_columns
)

fwrite(
    draws_dt,
    file.path(output_dir, "../samplers/rapm_posterior_draws.csv")
)
