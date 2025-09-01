//
// Stan model for mixed-effects binomial regression
//
data {
  int<lower=1> N;
  int<lower=1> P;
  int<lower=1> L;
  int<lower=1> Q;
  array[N] int<lower=0> y;
  array[N] int<lower=0> aleph;
  matrix[N, P] X;
  matrix[N, Q] Z_tilde;
  array[N] int ll;
  real<lower=Q-1> nu_Sigma;
  cov_matrix[Q] Psi_Sigma;
  vector[P] mu_beta;
  cov_matrix[P] Sigma_beta;
}

parameters {
  vector[L*Q + P] theta;
  cov_matrix[Q] Sigma;
}

transformed parameters {
  vector[L*Q] u;
  vector[P] beta;
  
  u = theta[1:L*Q];
  beta = theta[(L*Q + 1):(L*Q + P)];
}

model {
  for (n in 1:N) {
    y[n] ~ binomial(aleph[n], Phi(dot_product(X[n], beta) + dot_product(Z_tilde[n], u[((ll[n] - 1)*Q + 1):(ll[n]*Q)])));
  }
  for (l in 1:L) {
    u[((l - 1)*Q + 1):(l*Q)] ~ multi_normal(rep_vector(0, Q), Sigma);
  }
  Sigma ~ inv_wishart(nu_Sigma, Psi_Sigma);
  beta ~ multi_normal(mu_beta, Sigma_beta);
}
