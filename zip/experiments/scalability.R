
# Timing experiments for scalability
# Mixed-effects ZIP regression

set.seed(1)

source("setup.R")
source("zip/methods/ep_nsm.R")

sourceCpp("zip/methods/ep.cpp")
sourceCpp("zip/methods/ep_nsm.cpp")

mcmc_tilted_s <- suppressMessages(cmdstan_model("binom/methods/tilted_s.stan", stanc_options = list("O1")))
mcmc_tilted_g <- suppressMessages(cmdstan_model("binom/methods/tilted_g.stan", stanc_options = list("O1")))

N_group <- 10
P <- 8
L_vals <- seq(from = 100, to = 900, by = 100)
Q <- 2

nu_Sigma <- Q + 2
Psi_Sigma <- diag(Q)
mu_lambda <- 0
Sigma_lambda <- 10000
sigma_2_beta <- 10000
mu_beta <- numeric(P)
Sigma_beta <- sigma_2_beta*diag(P)

beta <- rep(c(0.25, -0.25), 4)
lambda <- qlogis(0.05)
Sigma <- 0.5*diag(Q)

scalability_df <- data.frame(L = double(), method = character(), rep = double(), sec = double())

for (L in L_vals) {
  print(paste0("Current L: ", L))
  
  N <- L*N_group
  
  y <- numeric(N)
  o <- rep(0, N)
  X <- cbind(1, matrix(rnorm(N*(P - 1)), nrow = N))
  Z_tilde <- cbind(1, matrix(rnorm(N*(Q - 1)), nrow = N))
  ll <- rep(1:L, each = N_group)
  
  u <- matrix(0, nrow = Q, ncol = L)
  for (l in 1:L) {
    u[, l] <- rmvnorm(1, sigma = Sigma)
  }
  
  for (n in 1:N) {
    if (runif(1) < plogis(lambda)) {
      y[n] <- 0
    } else {
      y[n] <- rpois(1, exp(t(Z_tilde[n, ])%*%u[, ll[n]] + t(X[n, ])%*%beta))
    }
  }
  
  for (i in 1:timing_reps) {
    ep_start_time <- proc.time()
    
    ep_res <- ep(N, P, L, Q, y, o, X, Z_tilde, ll - 1,
                 nu_Sigma, Psi_Sigma, mu_lambda, Sigma_lambda, mu_beta, Sigma_beta,
                 rep(0, 2), diag(2), rep(0, Q), diag(Q), Q + 2, diag(Q),
                 1, 0.5, 4, 100,
                 0.05, 0.05, 20, 5, F)
    
    ep_marginals <- ep_get_marginals(N, P, L, Q, ep_res$B_11, ep_res$d_1, ep_res$d_2, ep_res$B_12_til, ep_res$d_1_til, ep_res$S_inv)
    ep_samples <- ep_get_samples(N, P, L, Q, ep_res$B_11, ep_res$d_1, ep_res$d_2, ep_res$B_12_til, ep_res$d_1_til, ep_res$S, ep_res$nu_dot, ep_res$Psi_dot, n_eval_samples)
    
    ep_time <- proc.time() - ep_start_time
    scalability_df <- scalability_df |> add_row(L = L, method = "EP", rep = i, sec = ep_time[["elapsed"]])
    
    ep_ns_start_time <- proc.time()
    
    ep_ns_res <- ep_ns(N, P, L, Q, y, o, X, Z_tilde, ll - 1,
                       nu_Sigma, Psi_Sigma, mu_lambda, Sigma_lambda, mu_beta, Sigma_beta,
                       rep(0, 2), diag(2), rep(0, Q), diag(Q), Q + 2, diag(Q),
                       1, 0.5, 4, 100,
                       0.05, 0.05, 20, 5, F)
    
    ep_ns_marginals <- ep_ns_get_marginals(N, P, L, Q, ep_ns_res$mu_dot, ep_ns_res$Sigma_dot)
    ep_ns_samples <- ep_ns_get_samples(N, P, L, Q, ep_ns_res$mu_dot, ep_ns_res$Sigma_dot, ep_ns_res$nu_dot, ep_ns_res$Psi_dot, n_eval_samples)
    
    ep_ns_time <- proc.time() - ep_ns_start_time
    scalability_df <- scalability_df |> add_row(L = L, method = "EP-NS", rep = i, sec = ep_ns_time[["elapsed"]])
  }
}

scalability_df_summary <- scalability_df |> 
  group_by(L, method) |> 
  summarise(mean_sec = mean(sec), sd_sec = sd(sec)) |> 
  ungroup() |> 
  mutate(model = "zip")

save(scalability_df_summary, file = "zip/results/scalability.RData")
