//
// Stan model for mixed-effects ZIP regression
//
data {
  int<lower=1> N;
  int<lower=1> P;
  int<lower=1> L;
  int<lower=1> Q;
  array[N] int<lower=0> y;
  vector[N] o;
  matrix[N, P] X;
  matrix[N, Q] Z_tilde;
  array[N] int ll;
  real<lower=Q-1> nu_Sigma;
  cov_matrix[Q] Psi_Sigma;
  real mu_lambda;
  real<lower=0> Sigma_lambda;
  vector[P] mu_beta;
  cov_matrix[P] Sigma_beta;
}

parameters {
  vector[L*Q + 1 + P] theta;
  cov_matrix[Q] Sigma;
}

transformed parameters {
  vector[L*Q] u;
  real lambda;
  vector[P] beta;
  
  u = theta[1:L*Q];
  lambda = theta[L*Q + 1];
  beta = theta[(L*Q + 2):(L*Q + 1 + P)];
}

model {
  for (n in 1:N) {
    if (y[n] == 0)
      target += log_sum_exp(bernoulli_lpmf(1 | inv_logit(lambda)), bernoulli_lpmf(0 | inv_logit(lambda)) + poisson_lpmf(0 | exp(X[n]*beta + Z_tilde[n]*u[((ll[n] - 1)*Q + 1):(ll[n]*Q)] + o[n])));
    else
      target += bernoulli_lpmf(0 | inv_logit(lambda)) + poisson_lpmf(y[n] | exp(X[n]*beta + Z_tilde[n]*u[((ll[n] - 1)*Q + 1):(ll[n]*Q)] + o[n]));
  }
  for (l in 1:L) {
    u[((l - 1)*Q + 1):(l*Q)] ~ multi_normal(rep_vector(0, Q), Sigma);
  }
  Sigma ~ inv_wishart(nu_Sigma, Psi_Sigma);
  lambda ~ normal(mu_lambda, Sigma_lambda);
  beta ~ multi_normal(mu_beta, Sigma_beta);
}
