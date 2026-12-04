data {
    // Training data
    int<lower=1> N;
    vector[N] rapm_next;

    int<lower=1> age_n;
    array[N] int<lower=1, upper=age_n> age_id;

    int<lower=1> player_n;
    array[N] int<lower=1, upper=player_n> player_id;

    // Draft slot (picks 1..draft_n; undrafted handled by a flag)
    int<lower=2> draft_n;
    array[N] int<lower=1, upper=draft_n> draft_id;
    vector<lower=0, upper=1>[N] drafted;     // 0 for undrafted
    vector<lower=0, upper=1>[N] miss_lag2;   // missing_lag2 indicator

    int<lower=1> P;
    matrix[N, P] X;

    // Test data: predictors and identifiers only
    int<lower=0> N_test;
    array[N_test] int<lower=1, upper=age_n> age_id_test;
    array[N_test] int<lower=1, upper=player_n> player_id_test;
    array[N_test] int<lower=1, upper=draft_n> draft_id_test;
    vector<lower=0, upper=1>[N_test] drafted_test;
    vector<lower=0, upper=1>[N_test] miss_lag2_test;
    matrix[N_test, P] X_test;
}

parameters {
    real alpha;
    vector[P] beta;

    real<lower=1e-6> gamma_age_scale;
    sum_to_zero_vector[age_n] gamma_age;

    real<lower=1e-6> gamma_player_scale;
    sum_to_zero_vector[player_n] gamma_player;

    real<lower=1e-6> gamma_draft_scale;
    sum_to_zero_vector[draft_n] gamma_draft;
    real delta_draft;   // how much the draft effect is amplified when lag2 is missing

    real<lower=1e-6> sigma_rapm;
}

transformed parameters {
    vector[age_n] gamma_age_star =
        gamma_age * gamma_age_scale;

    vector[player_n] gamma_player_star =
        gamma_player * gamma_player_scale;

    vector[draft_n] gamma_draft_star =
        gamma_draft * gamma_draft_scale;

    vector[N] lp_rapm;
    vector[N_test] lp_test;

    lp_rapm =
        alpha
        + gamma_age_star[age_id]
        + gamma_player_star[player_id]
        + gamma_draft_star[draft_id] .* drafted .* (1 + delta_draft * miss_lag2)
        + X * beta;

    lp_test =
        alpha
        + gamma_age_star[age_id_test]
        + gamma_player_star[player_id_test]
        + gamma_draft_star[draft_id_test] .* drafted_test
            .* (1 + delta_draft * miss_lag2_test)
        + X_test * beta;
}

model {
    alpha ~ std_normal();

    to_vector(gamma_player) ~ std_normal();
    gamma_player_scale ~ std_normal();

    // Age random walk (unit-scale increments; scaled in transformed parameters)
    for (i in 2:age_n) {
        (gamma_age[i] - gamma_age[i-1]) ~ std_normal();
    }
    gamma_age_scale ~ std_normal();

    // Draft-slot random walk, same construction
    for (i in 2:draft_n) {
        (gamma_draft[i] - gamma_draft[i-1]) ~ std_normal();
    }
    gamma_draft_scale ~ std_normal();
    delta_draft ~ normal(0, 0.5);

    beta ~ std_normal();

    sigma_rapm ~ normal(0, 1);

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
