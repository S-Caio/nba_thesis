
data {
    // Training data
    int<lower=1> N;
    vector[N] rapm_next;

    int<lower=1> player_n;
    array[N] int<lower=1, upper=player_n> player_id;

    int<lower=1> P;
    matrix[N, P] X;

    // Test data: predictors and identifiers only
    int<lower=0> N_test;
    array[N_test] int<lower=1, upper=player_n> player_id_test;
    matrix[N_test, P] X_test;
}

parameters {
    real alpha;
    vector[P] beta;

    real<lower=1e-6> gamma_player_scale;
    sum_to_zero_vector[player_n] gamma_player;

    real<lower=1e-6> sigma_rapm;
}

transformed parameters {
    vector[player_n] gamma_player_star =
        gamma_player * gamma_player_scale;

    vector[N] lp_rapm;
    vector[N_test] lp_test;

    lp_rapm =
        alpha
        + gamma_player_star[player_id]
        + X * beta;

    lp_test =
        alpha
        + gamma_player_star[player_id_test]
        + X_test * beta;
}

model {
    alpha ~ std_normal();

    to_vector(gamma_player) ~ std_normal();
    gamma_player_scale ~ std_normal();

    beta ~ std_normal();

    sigma_rapm ~ std_normal();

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
}
