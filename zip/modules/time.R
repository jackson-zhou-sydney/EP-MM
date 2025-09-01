
# Evaluate run time for mixed-effects ZIP regression

set.seed(1)

time_df <- data.frame(method = character(), rep = double(), sec = double())

for (i in 1:timing_reps) {
  ## EP
  ep_start_time <- proc.time()
  
  ep_res <- ep(N, P, L, Q, y, o, X, Z_tilde, ll - 1,
               nu_Sigma, Psi_Sigma, mu_lambda, Sigma_lambda, mu_beta, Sigma_beta,
               rep(0, 2), diag(2), rep(0, Q), diag(Q), Q + 2, diag(Q),
               1, 0.8, 4, 100,
               0.05, 0.05, 20, 5, F)
  
  ep_marginals <- ep_get_marginals(N, P, L, Q, ep_res$B_11, ep_res$d_1, ep_res$d_2, ep_res$B_12_til, ep_res$d_1_til, ep_res$S_inv)
  ep_samples <- ep_get_samples(N, P, L, Q, ep_res$B_11, ep_res$d_1, ep_res$d_2, ep_res$B_12_til, ep_res$d_1_til, ep_res$S, ep_res$nu_dot, ep_res$Psi_dot, n_eval_samples)
  
  ep_time <- proc.time() - ep_start_time
  time_df <- time_df |> add_row(method = "ep", rep = i, sec = ep_time[["elapsed"]])
  
  ## EP-NSM
  ep_nsm_start_time <- proc.time()
  
  ep_nsm_res <- ep_nsm(N, P, L, Q, y, o, X, Z_tilde, ll,
                       nu_Sigma, Psi_Sigma, mu_lambda, Sigma_lambda, mu_beta, Sigma_beta,
                       rep(0, 2), diag(2), rep(0, Q + 0.5*Q*(Q + 1)), diag(Q + 0.5*Q*(Q + 1)), rep(0, 0.5*Q*(Q + 1)), diag(0.5*Q*(Q + 1)),
                       mcmc_tilted_s, mcmc_tilted_g,
                       0.8, 0.5, 4, 100,
                       0.05, 20, 5, 2000, F)
  
  ep_nsm_marginals_full <- ep_nsm_get_marginals(N, P, L, Q, ep_nsm_res$mu_dot, ep_nsm_res$Sigma_dot)
  
  ep_nsm_marginals <- list(mu = ep_nsm_marginals_full$mu[-((L*Q + 1):(L*Q + 0.5*Q*(Q + 1)))],
                           Sigma = ep_nsm_marginals_full$Sigma[-((L*Q + 1):(L*Q + 0.5*Q*(Q + 1)))])
  
  ep_nsm_marginals_2 <- list(mu = ep_nsm_marginals$mu[c(1:(L*Q), L*Q + P + 1, (L*Q + 1):(L*Q + P))],
                             Sigma = ep_nsm_marginals$Sigma[c(1:(L*Q), L*Q + P + 1, (L*Q + 1):(L*Q + P))])
  
  ep_nsm_samples <- ep_nsm_get_samples(N, P, L, Q, ep_nsm_res$mu_dot, ep_nsm_res$Sigma_dot, n_eval_samples)
  ep_nsm_samples_2 <- ep_nsm_samples[, c(1:(L*Q), L*Q + P + 1, (L*Q + 1):(L*Q + P), (L*Q + P + 1 + 1):(L*Q + P + 1 + 0.5*Q*(Q + 1)))]
  
  ep_nsm_time <- proc.time() - ep_nsm_start_time
  time_df <- time_df |> add_row(method = "ep_nsm", rep = i, sec = ep_nsm_time[["elapsed"]])
  
  ## INLA
  inla_start_time <- proc.time()
  
  inla_res <- inla(as.formula(paste0("y ~ 0 + ", inla_latent_main, inla_latent_copies, " + ", paste0("X", 1:P, collapse = " + "))),
                   family = "zeroinflatedpoisson1",
                   offset = o,
                   control.family = list(hyper = list(prob = list(prior = "normal", param = c(mu_lambda, 1/Sigma_lambda)))),
                   control.fixed = list(prec = 1/sigma_2_beta, prec.intercept = 1/sigma_2_beta),
                   control.compute = list(config = T),
                   data = df,
                   num.threads = inla_threads)
  
  inla_samples_raw <- inla.posterior.sample(n_eval_samples, inla_res,
                                            selection = select_list,
                                            num.threads = inla_threads) |> transpose()
  
  inla_time <- proc.time() - inla_start_time
  time_df <- time_df |> add_row(method = "inla", rep = i, sec = inla_time[["elapsed"]])
  
  ## GVB
  gvb_1_start_time <- proc.time()
  
  invisible(system(paste(julia_path, "zip/methods/gvb.jl time_1"), intern = T))
  
  gvb_1_time <- proc.time() - gvb_1_start_time
  
  gvb_2_start_time <- proc.time()
  
  invisible(system(paste(julia_path, "zip/methods/gvb.jl time_2"), intern = T))
  
  gvb_2_time <- proc.time() - gvb_2_start_time
  
  time_df <- time_df |> add_row(method = "gvb", rep = i, sec = (gvb_2_time - gvb_1_time)[["elapsed"]])
}

time_df <- time_df |> 
  group_by(method) |> 
  summarise(mean_sec = round(mean(sec), 1), 
            sd_sec = round(sd(sec), 1)) |> 
  slice(match(c("ep", "ep_nsm", "inla", "gvb"), method))

save(time_df, file = paste0("zip/results/", dataset, "_time.RData"))
