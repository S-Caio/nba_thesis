data{
    int<lower=0> N;
    vector[N] rapm_next; // My target variable

    int<lower = 1> age_n;
    array[N] int<lower = 1, upper = age_n> age_id;

    int<lower=1> player_n;
    array[N] int<lower = 1, upper = player_n> player_id;

    int<lower=1> P; // Number of fixed effects
    matrix[N, P] X;
}
parameters{
    real alpha; // Intercept

    vector[P] beta; // Beta for age_next

    real<lower=1e-6> gamma_age_scale;
    sum_to_zero_vector[age_n] gamma_age;

    real<lower=1e-6> gamma_player_scale;
    sum_to_zero_vector[player_n] gamma_player;

    real<lower = 1e-6> sigma_rapm;

    real<lower = 2> nu;
}
transformed parameters {
   vector[N] lp_rapm; // latent RAPM rating

   // Non-centred parametrisation
   vector[age_n] gamma_age_star = gamma_age * gamma_age_scale;
   vector[player_n] gamma_player_star = gamma_player * gamma_player_scale;

   
    lp_rapm = alpha + gamma_age_star[age_id] + gamma_player_star[player_id] + X * beta;
}
model {
    alpha ~ std_normal();

    // Standard random effects
    to_vector(gamma_player) ~ std_normal();
    gamma_player_scale ~ std_normal();

    // Random walk-prior
    // sum(gamma_age) ~ normal(0, 0.001 * age_n); // Soft sum-to-zero constraint
    for (i in 2:age_n) {
        (gamma_age[i] - gamma_age[i-1])
            ~ normal(0, gamma_age_scale);
    }
    gamma_age_scale ~ std_normal();

    beta ~ std_normal();

    sigma_rapm ~ std_normal();
    nu - 2 ~ exponential(0.05);
    rapm_next ~ student_t(nu, lp_rapm, sigma_rapm);
}
generated quantities {
    vector[N] rapm_rep;
    vector[N] log_lik;

    for (n in 1:N) {
        rapm_rep[n] = student_t_rng(
            nu,
            lp_rapm[n],
            sigma_rapm
        );

        log_lik[n] = student_t_lpdf(
            rapm_next[n] | nu, lp_rapm[n], sigma_rapm
        );
    }
}
