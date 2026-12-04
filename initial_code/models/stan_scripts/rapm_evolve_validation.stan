
data {
    // Training data
    int<lower=1> N;
    vector[N] rapm_next;

    int<lower=1> age_n;
    array[N] int<lower=1, upper=age_n> age_id;

    int<lower=1> player_n;
    array[N] int<lower=1, upper=player_n> player_id;

    int<lower=1> P;
    matrix[N, P] X;

    // SPLINE
    int<lower=1> K;
    matrix[N, K] B;
    

    // Test data: predictors and identifiers only
    int<lower=0> N_test;
    array[N_test] int<lower=1, upper=age_n> age_id_test;
    array[N_test] int<lower=1, upper=player_n> player_id_test;
    matrix[N_test, P] X_test;
    // SPLINE
    matrix[N_test, K] B_test;
}

parameters {
    real alpha;
    vector[P] beta;

    real<lower=1e-6> gamma_age_scale;
    sum_to_zero_vector[age_n] gamma_age;

    real<lower=1e-6> gamma_player_scale;
    sum_to_zero_vector[player_n] gamma_player;

    // SPLINE
    vector[K] w_raw;
    real<lower=1e-6> w_scale;

    real<lower=1e-6> sigma_rapm;
}

transformed parameters {
    vector[age_n] gamma_age_star =
        gamma_age * gamma_age_scale;

    vector[player_n] gamma_player_star =
        gamma_player * gamma_player_scale;

    vector[K] w = w_raw * w_scale;

    vector[N] lp_rapm;
    vector[N_test] lp_test;

    lp_rapm =
        alpha
        + gamma_age_star[age_id]
        + gamma_player_star[player_id]
        + X * beta
        + B * w;

    lp_test =
        alpha
        + gamma_age_star[age_id_test]
        + gamma_player_star[player_id_test]
        + X_test * beta
        + B_test * w;
}

model {
    alpha ~ std_normal();

    to_vector(gamma_player) ~ std_normal();
    gamma_player_scale ~ std_normal();

    for (i in 2:age_n) {
        (gamma_age[i] - gamma_age[i-1])
            ~ std_normal();
    }
    gamma_age_scale ~ std_normal();

    beta ~ std_normal();

    sigma_rapm ~ std_normal();

    w_raw ~ std_normal();
    w_scale ~ normal(0, 0.5);

    rapm_next ~ normal(lp_rapm, sigma_rapm);
}

generated quantities {
    vector[N] rapm_rep;
    vector[N] log_lik;

    vector[N_test] rapm_test_rep;

    for (n in 1:N) {
        rapm_rep[n] =
            normal_rng(lp_rapm[n], sigma_rapm);

        log_lik[n] =
            normal_lpdf(
                rapm_next[n] | lp_rapm[n], sigma_rapm
            );

    }

    for (n in 1:N_test) {
        rapm_test_rep[n] =
            normal_rng(lp_test[n], sigma_rapm);
    }

    vector[N_test] log_lik_test;
}
