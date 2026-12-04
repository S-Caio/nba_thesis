# ============================================================
# 0. Libraries and settings
# ============================================================

library(data.table)
library(ggplot2)
library(cmdstanr)
library(posterior)

options(bitmapType = "cairo")
set.seed(1234)

output_dir <- "nba_thesis/initial_code/results/player_exit"
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

# ============================================================
# 1. Load and prepare data
# ============================================================

dt <- fread("nba_thesis/initial_code/data/processed/player_exit_table.csv")

# 2017-18 has is_player_last_season = 1 for everyone (no later season
# to check against), so the label is meaningless there. Drop it.
dt <- dt[season != "2017-18"]

dt[, season_year := as.integer(substr(season, 1, 4))]

stopifnot(
    !anyNA(dt$AGE),
    !anyNA(dt$`WOWY RAPM`),
    !anyNA(dt$is_player_last_season),
    all(dt$is_player_last_season %in% c(0, 1))
)

# ============================================================
# 2. Temporal train / test split
# ============================================================

# Train: 2006-07 ... 2014-15
# Test : 2015-16 and 2016-17
train_dt <- copy(dt[season_year <= 2014])
test_dt  <- copy(dt[season_year >= 2015])

cat("Training seasons:", paste(sort(unique(train_dt$season)), collapse = ", "), "\n")
cat("Test seasons:    ", paste(sort(unique(test_dt$season)), collapse = ", "), "\n\n")

cat("Exit counts (train):\n")
print(train_dt[, .(n = .N, exits = sum(is_player_last_season),
                   exit_rate = mean(is_player_last_season)), by = season])
cat("\nExit counts (test):\n")
print(test_dt[, .(n = .N, exits = sum(is_player_last_season),
                  exit_rate = mean(is_player_last_season)), by = season])

# ============================================================
# 3. Consistent age coding
# ============================================================
# Built from all remaining data so ages seen only in test can still be
# indexed. Their effect is informed only through the random-walk prior.

age_levels <- sort(unique(dt$AGE))
age_n <- length(age_levels)

train_dt[, age_id := match(AGE, age_levels)]
test_dt[,  age_id := match(AGE, age_levels)]

cat("\nAges only in test:",
    setdiff(unique(test_dt$AGE), unique(train_dt$AGE)), "\n")

# ============================================================
# 4. Stan data and fit
# ============================================================

stan_data <- list(
    N = nrow(train_dt),
    player_exit_decision = train_dt$is_player_last_season,
    age_n = age_n,
    age_id = train_dt$age_id,
    P = 1,
    X = as.matrix(train_dt[, "WOWY RAPM"]),

    N_test = nrow(test_dt),
    age_id_test = test_dt$age_id,
    X_test = as.matrix(test_dt[, "WOWY RAPM"])
)

model <- cmdstan_model(
    stan_file = "nba_thesis/initial_code/models/stan_scripts/player_exit_model.stan"
)

fit <- model$sample(
    data = stan_data,
    seed = 39268,
    chains = 4,
    parallel_chains = 4,
    iter_warmup = 1000,
    iter_sampling = 1000,
    refresh = 200
)

print(fit$summary(c("alpha", "beta", "gamma_age_scale")))

# ============================================================
# 5. Out-of-sample predicted probabilities
# ============================================================

p_draws <- as_draws_matrix(fit$draws("p_test"))

pred <- copy(test_dt)
pred[, p := colMeans(p_draws)]
pred[, p_lower := apply(p_draws, 2, quantile, probs = 0.025)]
pred[, p_upper := apply(p_draws, 2, quantile, probs = 0.975)]
pred[, y := is_player_last_season]

# ============================================================
# 6. Metric helpers
# ============================================================

clip <- function(p, eps = 1e-12) pmin(pmax(p, eps), 1 - eps)

brier    <- function(p, y) mean((p - y)^2)
log_loss <- function(p, y) -mean(y * log(clip(p)) + (1 - y) * log(1 - clip(p)))

# AUC via the Mann-Whitney statistic (ties get average rank).
auc <- function(p, y) {
    r  <- frank(p, ties.method = "average")
    n1 <- sum(y == 1); n0 <- sum(y == 0)
    (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

# Average precision (area under the precision-recall curve).
avg_precision <- function(p, y) {
    o <- order(p, decreasing = TRUE)
    y <- y[o]
    prec <- cumsum(y) / seq_along(y)
    sum(prec[y == 1]) / sum(y)
}

# Share of true exits captured among the k highest-probability players.
recall_at_k <- function(p, y, k) {
    o <- order(p, decreasing = TRUE)
    sum(y[o][seq_len(k)]) / sum(y)
}

# Precision among the top k (k = number of true exits => R-precision).
precision_at_k <- function(p, y, k) {
    o <- order(p, decreasing = TRUE)
    mean(y[o][seq_len(k)])
}

# Calibration intercept (calibration-in-the-large) and slope.
# Perfect calibration: intercept 0, slope 1.
calib_fit <- function(p, y) {
    lp <- qlogis(clip(p, 1e-6))
    slope <- coef(glm(y ~ lp, family = binomial))[["lp"]]
    intercept <- coef(glm(y ~ offset(lp), family = binomial))[["(Intercept)"]]
    list(intercept = intercept, slope = slope)
}

# Expected calibration error with equal-count bins.
ece <- function(p, y, bins = 10) {
    b <- ceiling(frank(p, ties.method = "first") / length(p) * bins)
    d <- data.table(p, y, b)[, .(p = mean(p), y = mean(y), n = .N), by = b]
    sum(d$n * abs(d$p - d$y)) / sum(d$n)
}

all_metrics <- function(p, y, base_rate) {
    cf <- calib_fit(p, y)
    k  <- sum(y)
    brier_ref <- brier(rep(base_rate, length(y)), y)
    data.table(
        n = length(y),
        exits = k,
        exit_rate = mean(y),
        mean_pred = mean(p),
        Brier = brier(p, y),
        Brier_skill = 1 - brier(p, y) / brier_ref,   # vs. constant base rate
        LogLoss = log_loss(p, y),
        LogLoss_baseline = log_loss(rep(base_rate, length(y)), y),
        ECE = ece(p, y),
        Calib_intercept = cf$intercept,
        Calib_slope = cf$slope,
        AUC = auc(p, y),
        AvgPrecision = avg_precision(p, y),
        Precision_at_k = precision_at_k(p, y, k),    # k = # true exits
        Recall_top10pct = recall_at_k(p, y, ceiling(0.10 * length(y))),
        Recall_top20pct = recall_at_k(p, y, ceiling(0.20 * length(y)))
    )
}

# The baseline is the training exit rate (what you'd know before the test period).
base_rate <- mean(train_dt$is_player_last_season)

# ============================================================
# 7. Evaluation: overall and by season
# ============================================================

overall_metrics <- all_metrics(pred$p, pred$y, base_rate)

season_metrics <- pred[
    , all_metrics(p, y, base_rate), by = season
]

cat("\nOverall out-of-sample evaluation:\n")
print(t(overall_metrics))
cat("\nBy season:\n")
print(season_metrics)

fwrite(overall_metrics, file.path(output_dir, "metrics_overall.csv"))
fwrite(season_metrics,  file.path(output_dir, "metrics_by_season.csv"))

# Comparison against a simple one-feature ranking: lower RAPM = more likely exit.
cat("\nAUC of -WOWY RAPM alone (sanity check):",
    round(auc(-pred$`WOWY RAPM`, pred$y), 4), "\n")

# ============================================================
# 8. Reliability (calibration) plot
# ============================================================

n_bins <- 10

wilson <- function(k, n, z = 1.96) {
    ph <- k / n
    centre <- (ph + z^2 / (2 * n)) / (1 + z^2 / n)
    half <- z * sqrt(ph * (1 - ph) / n + z^2 / (4 * n^2)) / (1 + z^2 / n)
    list(lower = centre - half, upper = centre + half)
}

make_calibration <- function(d, by_season = FALSE) {
    d <- copy(d)
    grp <- if (by_season) "season" else NULL
    d[, bin := ceiling(frank(p, ties.method = "first") / .N * n_bins), by = grp]
    out <- d[, .(
        mean_pred = mean(p),
        obs_rate = mean(y),
        k = sum(y),
        n = .N
    ), by = c(grp, "bin")]
    ci <- wilson(out$k, out$n)
    out[, `:=`(obs_lower = ci$lower, obs_upper = ci$upper)]
    out
}

calib_all <- make_calibration(pred)
calib_season <- make_calibration(pred, by_season = TRUE)

fwrite(calib_all, file.path(output_dir, "calibration_table.csv"))
print(calib_all)

p_calib <- ggplot(calib_all, aes(mean_pred, obs_rate)) +
    geom_abline(linetype = "dashed", color = "red") +
    geom_errorbar(aes(ymin = obs_lower, ymax = obs_upper),
                  width = 0.005, color = "steelblue") +
    geom_point(size = 2) +
    geom_line() +
    labs(title = "Reliability: out-of-sample exit probabilities",
         subtitle = "Equal-count bins; bars = 95% Wilson intervals on observed rate",
         x = "Mean predicted exit probability",
         y = "Observed exit rate") +
    theme_bw()
print(p_calib)
ggsave(file.path(output_dir, "calibration.pdf"), p_calib, width = 7, height = 6)

p_calib_season <- ggplot(calib_season, aes(mean_pred, obs_rate)) +
    geom_abline(linetype = "dashed", color = "red") +
    geom_errorbar(aes(ymin = obs_lower, ymax = obs_upper),
                  width = 0.005, color = "steelblue") +
    geom_point(size = 2) +
    geom_line() +
    facet_wrap(~season) +
    labs(title = "Reliability by test season",
         x = "Mean predicted exit probability",
         y = "Observed exit rate") +
    theme_bw()
print(p_calib_season)
ggsave(file.path(output_dir, "calibration_by_season.pdf"),
       p_calib_season, width = 10, height = 5)

# ============================================================
# 9. Ranking: ROC, cumulative gains, predicted probs by outcome
# ============================================================

# ROC curve
roc_dt <- function(p, y) {
    o <- order(p, decreasing = TRUE)
    y <- y[o]
    data.table(fpr = c(0, cumsum(1 - y) / sum(1 - y)),
               tpr = c(0, cumsum(y) / sum(y)))
}

roc_all <- rbind(
    roc_dt(pred$p, pred$y)[, season := "All test"],
    pred[, roc_dt(p, y), by = season]
)

p_roc <- ggplot(roc_all, aes(fpr, tpr, color = season)) +
    geom_abline(linetype = "dashed", color = "grey50") +
    geom_line(linewidth = 0.8) +
    labs(title = "ROC curve (out of sample)",
         subtitle = sprintf("Overall AUC = %.3f", overall_metrics$AUC),
         x = "False positive rate", y = "True positive rate",
         color = NULL) +
    coord_equal() +
    theme_bw()
print(p_roc)
ggsave(file.path(output_dir, "roc.pdf"), p_roc, width = 6, height = 6)

# Cumulative gains: fraction of all exits captured vs. fraction of
# players flagged, sorted by predicted probability.
gains_dt <- function(p, y) {
    o <- order(p, decreasing = TRUE)
    y <- y[o]
    data.table(frac_players = seq_along(y) / length(y),
               frac_exits = cumsum(y) / sum(y))
}

gains_all <- rbind(
    gains_dt(pred$p, pred$y)[, season := "All test"],
    pred[, gains_dt(p, y), by = season]
)

# "Perfect" ordering for reference
perfect <- data.table(
    frac_players = c(0, mean(pred$y), 1),
    frac_exits = c(0, 1, 1)
)

p_gains <- ggplot(gains_all, aes(frac_players, frac_exits, color = season)) +
    geom_line(data = perfect, aes(frac_players, frac_exits),
              inherit.aes = FALSE, color = "black", linetype = "dotted") +
    geom_abline(linetype = "dashed", color = "grey50") +
    geom_line(linewidth = 0.8) +
    labs(title = "Cumulative gains of exit probabilities",
         subtitle = "Dotted: perfect ranking; dashed: random ranking",
         x = "Fraction of players flagged (highest probability first)",
         y = "Fraction of actual exits captured",
         color = NULL) +
    theme_bw()
print(p_gains)
ggsave(file.path(output_dir, "gains.pdf"), p_gains, width = 7, height = 6)

# Distribution of predicted probability for exiters vs. stayers
p_sep <- ggplot(pred, aes(p, fill = factor(y, labels = c("Stayed", "Exited")))) +
    geom_histogram(position = "identity", alpha = 0.5, bins = 40) +
    facet_wrap(~season) +
    labs(title = "Predicted exit probability by actual outcome",
         x = "Predicted exit probability", y = "Count", fill = NULL) +
    theme_bw()
print(p_sep)
ggsave(file.path(output_dir, "probability_separation.pdf"),
       p_sep, width = 10, height = 5)

# ============================================================
# 10. Players with the highest exit probabilities, per test season
# ============================================================
# Check directly whether true exiters sit near the top of each season's
# ranking. Add a name column to this select if your table has one
# (e.g. PLAYER).

pred[, rank_in_season := frank(-p, ties.method = "first"), by = season]

top_k_report <- pred[, {
    k <- sum(y)
    .(n_exits = k,
      hits_in_top_k = sum(y[rank_in_season <= k]),
      R_precision = sum(y[rank_in_season <= k]) / k,
      hits_in_top_25 = sum(y[rank_in_season <= 25]),
      hits_in_top_50 = sum(y[rank_in_season <= 50]))
}, by = season]

cat("\nTop-k hit report (k = number of true exits that season):\n")
print(top_k_report)
fwrite(top_k_report, file.path(output_dir, "top_k_report.csv"))

fwrite(pred[order(season, rank_in_season)],
       file.path(output_dir, "test_predictions.csv"))

# ============================================================
# 11. Posterior predictive check on the number of exits
# ============================================================

exit_rep <- as_draws_matrix(fit$draws("exit_rep"))

ppc <- rbindlist(lapply(unique(pred$season), function(s) {
    idx <- which(pred$season == s)
    data.table(season = s, rep_exits = rowSums(exit_rep[, idx, drop = FALSE]),
               observed = sum(pred$y[idx]))
}))

p_ppc <- ggplot(ppc, aes(rep_exits)) +
    geom_histogram(bins = 30, fill = "grey70", color = "white") +
    geom_vline(aes(xintercept = observed), color = "red", linewidth = 1) +
    facet_wrap(~season, scales = "free") +
    labs(title = "Posterior predictive: total exits per test season",
         subtitle = "Red = observed number of exits",
         x = "Predicted number of exits", y = "Draws") +
    theme_bw()
print(p_ppc)
ggsave(file.path(output_dir, "ppc_total_exits.pdf"), p_ppc, width = 10, height = 5)

cat("\nAll analyses completed.\n")
