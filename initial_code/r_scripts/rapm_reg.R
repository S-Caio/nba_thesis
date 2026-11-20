
# ============================================================
# 0. Libraries and settings
# ============================================================

library(data.table)
library(ggplot2)
library(cmdstanr)
library(posterior)
library(bayesplot)
library(stringr)
library(splines)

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

# Extract season start years.
# Example: "2015-16" becomes 2015.

lag_dt[, season_year := as.integer(substr(season, 1, 4))]

lag_dt[, target_year :=
    as.integer(substr(season_afterwards, 1, 4))]

lag_dt[draft_position == "", draft_position := "Undrafted"]
lag_dt[draft_position == "Undrafted", draft_position := "61"]

stopifnot(
    !anyNA(lag_dt$season_year),
    !anyNA(lag_dt$target_year),
    !anyNA(lag_dt$rapm_next),
    !anyNA(lag_dt$rapm_lag)
)

stopifnot(
    all(is.finite(lag_dt$rapm_next)),
    all(is.finite(lag_dt$rapm_lag))
)


#########################################
lag_dt[, previous_delta := rapm_lag - rapm_lag2]

#########################################


##########################################
# lag_dt[, age_squared := age_next ** 2]

# lag_dt[, age_next := (age_next - mean(age_next) )/ sd(age_next)]
# lag_dt[, age_squared := (age_squared - mean(age_squared)) / sd(age_squared)]
# lag_dt[, rapm_lag := (rapm_lag - mean(rapm_lag) / sd)]
##########################################

# ============================================================
# 2. Temporal training/test split
# ============================================================

cutoff_year <- 2015

train_dt <- copy(
    lag_dt[target_year <= cutoff_year]
)

test_dt <- copy(
    lag_dt[target_year > cutoff_year]
)

cat("Training seasons:\n")
print(sort(unique(train_dt$season_afterwards)))

cat("\nTest seasons:\n")
print(sort(unique(test_dt$season_afterwards)))

# Standardising
mean_rapm_train <- train_dt[, mean(rapm_lag)] 
sd_rapm_train <- train_dt[, sd(rapm_lag)]

train_dt[, rapm_lag := (rapm_lag - mean_rapm_train) / sd_rapm_train]
train_dt[, rapm_next := (rapm_next - mean_rapm_train) / sd_rapm_train]

test_dt[, rapm_lag := (rapm_lag - mean_rapm_train) / sd_rapm_train]
test_dt[, rapm_next := (rapm_next - mean_rapm_train) / sd_rapm_train]


mean_delta2 <- train_dt[, mean(previous_delta, na.rm = TRUE)]
sd_previous_delta <- train_dt[, sd(previous_delta, na.rm = TRUE)] 

train_dt[, previous_delta := (previous_delta - mean_delta2) / sd_previous_delta]
test_dt[, previous_delta := (previous_delta - mean_delta2) / sd_previous_delta]

mean_poss_train <- train_dt[, mean(possessions)]
train_dt[,  poss_lag_scaled := possessions / mean_poss_train]
test_dt[, poss_lag_scaled := possessions / mean_poss_train]

train_dt[, log_poss_lag := log(possessions / mean_poss_train)]   # mean from training
train_dt[, rapm_x_poss  := rapm_lag * log_poss_lag]
test_dt[, log_poss_lag := log(possessions / mean_poss_train)]   # mean from training
test_dt[, rapm_x_poss  := rapm_lag * log_poss_lag]



# Fill in:
# nafill(train_dt, type = "const", "previous_data", fill = 0)
train_dt[, previous_delta := nafill(previous_delta, "const", fill = 0)]
test_dt[, previous_delta := nafill(previous_delta, "const", fill = 0)]


# ============================================================
# 3. Identify rookies
# ============================================================
training_players <- unique(
    as.character(train_dt$player)
)

# Keep only test players with an estimated training player effect

test_eval <- copy(
    test_dt[
        as.character(player) %in% training_players
    ]
)

cat("Test observations:", nrow(test_dt), "\n")
cat("Evaluated observations:", nrow(test_eval), "\n")
cat("Excluded observations:",
    nrow(test_dt) - nrow(test_eval), "\n")


# Important:
# We retain ALL training observations, including observations
# from 2006-07 and players first appearing in that season.
#
# Rookie exclusion is applied only to the test data.

# Exclude rookies from the test set only.

# test_eval <- copy(
#     test_dt[!(is_rookie)]
# )

# cat("\nTest observations before rookie exclusion:",
#     nrow(test_dt), "\n")

# cat("Test observations after rookie exclusion:",
#     nrow(test_eval), "\n")

# cat("\nExcluded rookie observations by season:\n")

# print(
#     test_dt[(is_rookie), .N, by = season_afterwards]
# )

# ============================================================
# 4. Construct consistent age and player IDs
# ============================================================

# Age categories are constructed using the entire dataset.
# This allows us to predict ages that appear only in test data.

age_levels <- sort(unique(lag_dt$age_next))

lag_dt[, age_id :=
    match(age_next, age_levels)]

train_dt[, age_id :=
    match(age_next, age_levels)]

test_eval[, age_id :=
    match(age_next, age_levels)]

age_n <- length(age_levels)

# Same for Draft SLOTS
draft_slot_levels <- sort(unique(as.numeric(lag_dt$draft_position)))

# lag_dt[, draft_position := factor(draft_position, levels = draft_slot_levels)]
lag_dt[, draft_pos_id := 
    match(draft_position, table = draft_slot_levels)]

train_dt[, draft_pos_id := 
    match(draft_position, table = draft_slot_levels)]

test_eval[, draft_pos_id := 
    match(draft_position, table = draft_slot_levels)]

num_draft_pos <- length(draft_slot_levels)

# Interaction
train_dt[, interact_draft_miss := draft_pos_id * missing_lag2]
test_eval[, interact_draft_miss :=  draft_pos_id * missing_lag2]

# Player IDs are constructed from training players only.
# Test players must have been observed in training.

player_levels <- sort(unique(as.character(train_dt$player)))

train_dt[, player_id :=
    match(as.character(player), player_levels)]

test_eval[, player_id :=
    match(as.character(player), player_levels)]

# Check that all evaluated players have a trained player effect.

if (anyNA(test_eval$player_id)) {
    stop(
        "Some non-rookie test players have no training player ID. ",
        "Investigate their season histories before proceeding."
    )
}

player_n <- length(player_levels)

cat("\nNumber of training players:", player_n, "\n")
cat("Number of age categories:", age_n, "\n")




K <- 6
B_obj   <- ns(train_dt$rapm_lag, df = K)           # knots at training quantiles
B_train <- unclass(B_obj)[, , drop = FALSE]        # plain matrix for Stan
B_test  <- unclass(predict(B_obj, test_eval$rapm_lag))[, , drop = FALSE]
K <- ncol(B_train)
# ============================================================
# 5. Prepare Stan data
# ============================================================
x_cols <- c("rapm_lag", "log_poss_lag", "rapm_x_poss")
P <- length(x_cols)


# make_stan_data <- function(train, test = NULL) {

#     if (is.null(test)) {
#         test <- train[0]
#     }

#     X_train <- as.matrix(train[, .(rapm_lag, age_next, age_squared)])
#     # X_train <- as.matrix(train_dt[, .(
#     #     rapm_lag
#     # )])
#     X_test <- as.matrix(test[, .(rapm_lag, age_next, age_squared)])

#     list(
#         N = nrow(train),
#         rapm_next = train$rapm_next,
#         # rapm_next = train$diff_ratings,

#         age_n = age_n,
#         age_id = train$age_id,

#         player_n = player_n,
#         player_id = train$player_id,


#         P = P,
#         X = X_train,

#         N_test = nrow(test),
#         age_id_test = test$age_id,
#         player_id_test = test$player_id,
#         X_test = X_test
#     )
# }

# make_stan_data <- function(train, test = NULL) {

#     if (is.null(test)) {
#         test <- train[0]
#     }

#     X_train <- as.matrix(train[, .(rapm_lag, log_poss_lag, rapm_x_poss)])
#     # X_train <- as.matrix(train_dt[, .(
#     #     rapm_lag
#     # )])
#     X_test <- as.matrix(test[, .(rapm_lag, log_poss_lag, rapm_x_poss)])

#     list(
#         N = nrow(train),
#         rapm_next = train$rapm_next,
#         # rapm_next = train$diff_ratings,

#         age_n = age_n,
#         age_id = train$age_id,

#         player_n = player_n,
#         player_id = train$player_id,

#         poss_lag = as.array(train$poss_lag_scaled),

#         P = P,
#         X = X_train,

#         N_test = nrow(test),
#         age_id_test = test$age_id,
#         player_id_test = test$player_id,
#         poss_lag_test = test$poss_lag_scaled,
#         X_test = X_test
#     )
# }

make_stan_data <- function(train, test, B_train, B_test) {
    list(
        N         = nrow(train),
        rapm_next = as.array(train$rapm_next),

        age_n     = age_n,
        age_id    = as.array(train$age_id),

        player_n  = player_n,
        player_id = as.array(train$player_id),

        P = length(x_cols),
        X = as.matrix(train[, ..x_cols]),

        K = ncol(B_train),
        B = B_train,

        N_test         = nrow(test),
        age_id_test    = as.array(test$age_id),
        player_id_test = as.array(test$player_id),
        X_test         = as.matrix(test[, ..x_cols]),
        B_test         = B_test,

        # only needed if you add log_lik_test:
        rapm_next_test = as.array(test$rapm_next)
    )
}

validation_data <- make_stan_data(train_dt, test_eval, B_train, B_test)

# validation_data <- make_stan_data(
#     train_dt,
#     test_eval
# )
validation_data$X
# ============================================================
# 6. Compile and fit validation model
# ============================================================

model_rapm <- cmdstan_model(
    stan_file =
        "nba_thesis/initial_code/stan_scripts/rapm_evolve_validation.stan"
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

print(fit_validation$summary( variables = c("alpha", "beta", "gamma_age_scale")))

# ============================================================
# 7. Extract out-of-sample predictions
# ============================================================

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
    file.path(output_dir, "observed_vs_predicted.pdf"),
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
    file.path(output_dir, "residuals.pdf"),
    p_residual,
    width = 10,
    height = 6
)

# ============================================================
# 11. Calibration by predicted RAPM
# ============================================================
pred_mean <- colMeans(lp_test_draws)

pred_lower <- apply(
    lp_test_draws, 2, quantile, probs = 0.025
)

pred_upper <- apply(
    lp_test_draws, 2, quantile, probs = 0.975
)

cal <- copy(predictions)

cal[, `:=`(
    predicted = pred_mean,
    predicted_lower = pred_lower,
    predicted_upper = pred_upper
)]

# Ten equally sized bins within each season
cal[, bin := frank(
    predicted,
    ties.method = "first"
)]

cal[, bin := ceiling(
    bin / .N * 10
), by = season_afterwards]

# Aggregate calibration statistics
calibration <- cal[
    ,
    .(
        mean_predicted = mean(predicted),
        mean_observed = mean(rapm_next),

        # Posterior uncertainty in expected RAPM
        lower = mean(predicted_lower),
        upper = mean(predicted_upper),

        n = .N
    ),
    by = .(season_afterwards, bin)
]

# Overall bias
overall_bias <- cal[
    ,
    mean(rapm_next - predicted)
]

# Plot
p_calibration <- ggplot(
    calibration,
    aes(
        x = mean_predicted,
        y = mean_observed
    )
) +
    geom_abline(
        intercept = 0,
        slope = 1,
        linetype = "dashed",
        color = "red"
    ) +
    geom_errorbar(
        aes(
            ymin = mean_observed,
            ymax = mean_observed
        ),
        alpha = 0
    ) +
    geom_point(
        size = 2.5,
        color = "steelblue"
    ) +
    geom_line(
        aes(group = 1),
        color = "steelblue"
    ) +
    facet_wrap(~season_afterwards) +
    labs(
        title = "Out-of-sample RAPM calibration",
        subtitle = sprintf(
            "Overall mean prediction bias: %.3f",
            overall_bias
        ),
        x = "Mean predicted RAPM",
        y = "Mean observed RAPM"
    ) +
    theme_bw()

print(p_calibration)


pred <- colMeans(fit_validation$draws("lp_test", format = "matrix"))
cal  <- data.table(pred = pred, obs = test_eval$rapm_next)
cal[, bin := cut(pred, quantile(pred, 0:10/10), include.lowest = TRUE)]
cal[, .(pred = mean(pred), obs = mean(obs), error = abs(mean(pred) - mean(obs)), n = .N), by = bin][order(bin)]
coef(lm(obs ~ pred, cal))   # slope should be about 1

p_bias <- ggplot(
    calibration,
    aes(
        x = mean_predicted,
        y = mean_observed - mean_predicted
    )
) +
    geom_hline(
        yintercept = 0,
        linetype = "dashed",
        color = "red"
    ) +
    geom_point(size = 2.5) +
    geom_line(aes(group = 1)) +
    facet_wrap(~season_afterwards) +
    labs(
        title = "Prediction bias across RAPM levels",
        x = "Mean predicted RAPM",
        y = "Mean observed - predicted RAPM"
    ) +
    theme_bw()

print(p_bias)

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
    file.path(output_dir, "rapm_distributions.pdf"),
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
        scales = "free"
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
    file.path(output_dir, "rapm_distributions_individual_draws.pdf"),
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
