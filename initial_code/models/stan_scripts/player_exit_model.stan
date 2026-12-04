data{
    int<lower=1> N;
    array[N] int<lower = 0, upper = 1> player_exit_decision;

    int<lower=1> age_n;
    array[N] int<lower=1, upper = age_n> age_id;

    int<lower = 1> P; // Fixed effects predictors
    matrix[N, P] X;

    // Held-out data (same age coding as training)
    int<lower=0> N_test;
    array[N_test] int<lower=1, upper = age_n> age_id_test;
    matrix[N_test, P] X_test;
}
parameters{
    real alpha;
    vector[P] beta;

    real<lower=1e-6> gamma_age_scale;
    sum_to_zero_vector[age_n] gamma_age;
}
transformed parameters {
   vector[age_n] gamma_age_star = gamma_age * gamma_age_scale;

   vector[N] lp;

   lp = alpha
   + gamma_age_star[age_id]
   + X * beta;
}
model{
    alpha ~ normal(0, 10);
    beta ~ normal(0, 10);

    for (i in 2:age_n) {
    (gamma_age[i] - gamma_age[i-1])
        ~ normal(0, gamma_age_scale);
    }

    gamma_age_scale ~ std_normal();

    player_exit_decision ~ bernoulli_logit(lp);
}
generated quantities {
    vector[N_test] lp_test;
    vector[N_test] p_test;
    array[N_test] int exit_rep;

    if (N_test > 0) {
        lp_test = alpha
            + gamma_age_star[age_id_test]
            + X_test * beta;
        p_test = inv_logit(lp_test);
        exit_rep = bernoulli_logit_rng(lp_test);
    }
}
