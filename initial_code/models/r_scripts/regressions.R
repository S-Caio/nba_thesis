#%%
# install.packages("data.table")
library(data.table)
library(ggplot2)
library(cmdstanr)
library(posterior)
library(bayesplot)

options(bitmapType = "cairo")
#%%
lag_dt = fread("nba_thesis/initial_code/data/processed/lagged_ratings.csv")

# Make age into a factor
lag_dt[, age_id := as.integer(factor(age_next))]

unique(lag_dt[, .(age_next, age_id)])[order(age_id)]
age_n <- uniqueN(lag_dt$age_next)

# Get player id
lag_dt[, player_id := as.integer(factor(player))]
unique(lag_dt[, .(player, player_id)])[order(player_id)]
player_n <- uniqueN(lag_dt$player_id)

fixed_effects <- as.matrix(lag_dt[, rapm_lag])
P <- dim(fixed_effects)[2]

# Setting up data for regression
evolution_reg_data <- list()

evolution_reg_data$N <- dim(lag_dt)[1]
evolution_reg_data$age_n <- age_n
evolution_reg_data$player_n <- player_n
evolution_reg_data$rapm_next <- lag_dt$rapm_next
evolution_reg_data$age_id <- lag_dt$age_id
evolution_reg_data$player_id <- lag_dt$player_id

evolution_reg_data$P <- P
evolution_reg_data$X <- fixed_effects

lag_dt[is.na(rapm_next)]

#%%
model_rapm <- cmdstan_model(
    stan_file = paste0('nba_thesis/initial_code/models/stan_scripts/rapm_evolve.stan'),
    cpp_options = list(stan_threads = TRUE)
)

fitted_model <- model_rapm$sample(
    data = evolution_reg_data,
    threads = parallel::detectCores(),
    parallel_chains = 2
)

print(fitted_model)

player_effect_sigma <- as_draws_matrix(fitted_model$draws("gamma_player_scale"))
print(paste0("The mean player effect scale parameter is: ", round(mean(player_effect_sigma), 4)))

# fitted_model$summary()

#%%
age_draws <- as_draws_matrix(
  fitted_model$draws("gamma_age_star")
)
age_dt <- as.data.table(age_draws)

age_dt[, draw := .I]

age_long <- melt(
  age_dt,
  id.vars = "draw",
  variable.name = "age_id",
  value.name = "effect"
)

age_long[, age_id := as.integer(
  gsub("gamma_age_star\\[|\\]", "", age_id)
)]

age_summary <- age_long[
  ,
  .(
    mean = mean(effect),
    median = median(effect),
    sd = sd(effect),
    lower = quantile(effect, 0.025),
    upper = quantile(effect, 0.975)
  ),
  by = age_id
]

p_age <- ggplot(age_summary, aes(x = age_id, y = mean)) +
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
  scale_x_continuous(
    breaks = age_summary$age_id
  ) +
  labs(
    title = "Posterior age effects",
    x = "Age",
    y = "Estimated RAPM effect"
  ) +
  theme_minimal()

print(p_age)


ggsave("age_effects.pdf", plot = p_age)

mcmc_intervals(
  age_draws,
  prob = 0.8,
  prob_outer = 0.95,
  point_est = "mean"
) +
  labs(
    title = "Posterior distributions of age effects",
    x = "Age effect"
  )

age_diff <- age_draws[, -1] - age_draws[, -ncol(age_draws)]

colnames(age_diff) <- paste0(
  "Age transition ", seq_len(ncol(age_diff))
)

mcmc_intervals(
  age_diff,
  prob = 0.8,
  prob_outer = 0.95,
  point_est = "mean"
) +
  geom_vline(
    xintercept = 0,
    linetype = "dashed"
  ) +
  labs(
    title = "Posterior age-to-age changes",
    x = "Change in RAPM effect"
  )


#%%
y <- lag_dt$rapm_next
draws <- fitted_model$draws("rapm_rep")

rapm_rep <- posterior::as_draws_matrix(draws)

yrep <- rapm_rep[1:300, ]

pp_check <- ppc_dens_overlay(
  y = y,
  yrep = yrep
)

pp_check

#%%
# Extract posterior draws
lp_draws <- fitted_model$draws("lp_rapm")

# Convert to matrix: iterations x observations
lp_matrix <- as_draws_matrix(lp_draws)

# Calculate posterior summaries for each observation
predictions <- data.frame(
  observed = y,
  predicted = apply(lp_matrix, 2, mean),
  lower = apply(lp_matrix, 2, quantile, probs = 0.025),
  upper = apply(lp_matrix, 2, quantile, probs = 0.975)
)

ggplot(predictions, aes(x = predicted, y = observed)) +

  # 45-degree reference line
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    color = "red"
  ) +

  # Horizontal credible intervals
  geom_errorbarh(
    aes(xmin = lower, xmax = upper),
    height = 0,
    alpha = 0.3
  ) +

  # Observations
  geom_point(alpha = 0.5, size = 1.5) +

  labs(
    x = "Posterior predicted RAPM",
    y = "Observed RAPM",
    title = "Observed vs. predicted RAPM",
    subtitle = "Points show posterior means; bars show 95% credible intervals"
  ) +

  theme_minimal()

#%%
# Student model
student_mod <- cmdstan_model(
    stan_file = paste0('nba_thesis/initial_code/models/stan_scripts/rapm_evolve_student.stan'),
    cpp_options = list(stan_threads = TRUE)
)

fit_student <- student_mod$sample(
    data = evolution_reg_data,
    threads = parallel::detectCores(),
    parallel_chains = 2
)

library(loo)

log_lik_student <- fit_student$draws(
    variables = "log_lik",
    format = "draws_array"
)
loo_student <- loo(log_lik_student)

log_lik_normal <- fitted_model$draws(
  variables = "log_lik",
  format = "draws_array"
)
loo_normal <- loo(log_lik_normal)

loo_compare(
    loo_student,
    loo_normal
)

pareto_k_table(loo_student)
pareto_k_table(loo_normal)

ggplot(predictions, aes(x = predicted, y = observed - predicted)) +
  geom_point(alpha = 0.3) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  geom_smooth(method = "loess") +
  theme_minimal()

#%%
library(dplyr)
residual_bins <- predictions %>%
  mutate(
    bin = ntile(predicted, 10)
  ) %>%
  group_by(bin) %>%
  summarise(
    mean_predicted = mean(predicted),
    mean_residual = mean(observed - predicted),
    sd_residual = sd(observed - predicted),
    n = n(),
    se = sd_residual / sqrt(n),
    .groups = "drop"
  )

ggplot(residual_bins, aes(x = mean_predicted, y = mean_residual)) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  geom_errorbar(
    aes(ymin = mean_residual - 1.96 * se,
        ymax = mean_residual + 1.96 * se),
    width = 0
  ) +
  geom_point(size = 2) +
  geom_line() +
  theme_minimal() +
  labs(
    x = "Mean predicted RAPM",
    y = "Mean residual (observed - predicted)",
    title = "Prediction calibration across RAPM"
  )
