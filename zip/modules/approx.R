
# Fit approximate methods (and MCMC) for mixed-effects ZIP regression

set.seed(1)

## MCMC
if (file.exists(paste0("zip/results/", dataset, "_mcmc.RData"))) {
  load(paste0("zip/results/", dataset, "_mcmc.RData"))
} else {
  mcmc <- cmdstan_model("zip/methods/mcmc.stan", stanc_options = list("O1"))
  stan_res <- mcmc$sample(data = list(N = N, P = P, L = L, Q = Q, y = y, o = o, X = X, Z_tilde = Z_tilde, ll = ll,
                                      nu_Sigma = nu_Sigma,
                                      Psi_Sigma = Psi_Sigma,
                                      mu_lambda = mu_lambda,
                                      Sigma_lambda = Sigma_lambda,
                                      mu_beta = mu_beta,
                                      Sigma_beta = Sigma_beta), 
                          seed = 1, 
                          chains = mcmc_chains, 
                          parallel_chains = mcmc_chains,
                          iter_sampling = mcmc_iter,
                          iter_warmup = mcmc_warmup,
                          max_treedepth = max_treedepth,
                          init = 0,
                          refresh = 1000)
  
  mcmc_samples_all <- as.matrix(stan_res$draws(format = "df"))
  mcmc_names <- colnames(mcmc_samples_all)
  
  mcmc_u_inds <- grep("u\\[", mcmc_names)
  mcmc_lambda_ind <- grep("lambda", mcmc_names)
  mcmc_beta_inds <- grep("beta\\[", mcmc_names)
  mcmc_Sigma_inds <- grep("Sigma\\[", mcmc_names)
  mcmc_Sigma_upper_inds <- mcmc_Sigma_inds[as.numeric(substr(mcmc_names[mcmc_Sigma_inds], 7, 7)) <= as.numeric(substr(mcmc_names[mcmc_Sigma_inds], 9, 9))]
  
  mcmc_samples <- mcmc_samples_all[, c(mcmc_u_inds, mcmc_lambda_ind, mcmc_beta_inds, mcmc_Sigma_upper_inds)]
  mcmc_mu <- colMeans(mcmc_samples)
  mcmc_Sigma <- var(mcmc_samples)
  mcmc_summary <- stan_res$summary()
  
  save(mcmc_samples, mcmc_mu, mcmc_Sigma, mcmc_summary, file = paste0("zip/results/", dataset, "_mcmc.RData"))
}

## EP
ep_res <- ep(N, P, L, Q, y, o, X, Z_tilde, ll - 1,
             nu_Sigma, Psi_Sigma, mu_lambda, Sigma_lambda, mu_beta, Sigma_beta,
             rep(0, 2), diag(2), rep(0, Q), diag(Q), Q + 2, diag(Q),
             1, 0.8, 4, 100,
             0.05, 0.05, 20, 5, T)

ep_marginals <- ep_get_marginals(N, P, L, Q, ep_res$B_11, ep_res$d_1, ep_res$d_2, ep_res$B_12_til, ep_res$d_1_til, ep_res$S_inv)
ep_samples <- ep_get_samples(N, P, L, Q, ep_res$B_11, ep_res$d_1, ep_res$d_2, ep_res$B_12_til, ep_res$d_1_til, ep_res$S, ep_res$nu_dot, ep_res$Psi_dot, n_eval_samples)

## EP-NSM
ep_nsm_res <- ep_nsm(N, P, L, Q, y, o, X, Z_tilde, ll,
                     nu_Sigma, Psi_Sigma, mu_lambda, Sigma_lambda, mu_beta, Sigma_beta,
                     rep(0, 2), diag(2), rep(0, Q + 0.5*Q*(Q + 1)), diag(Q + 0.5*Q*(Q + 1)), rep(0, 0.5*Q*(Q + 1)), diag(0.5*Q*(Q + 1)),
                     mcmc_tilted_s, mcmc_tilted_g,
                     0.8, 0.5, 4, 100,
                     0.05, 20, 5, 2000, T)

ep_nsm_marginals_full <- ep_nsm_get_marginals(N, P, L, Q, ep_nsm_res$mu_dot, ep_nsm_res$Sigma_dot)

ep_nsm_marginals <- list(mu = ep_nsm_marginals_full$mu[-((L*Q + 1):(L*Q + 0.5*Q*(Q + 1)))],
                         Sigma = ep_nsm_marginals_full$Sigma[-((L*Q + 1):(L*Q + 0.5*Q*(Q + 1)))])

ep_nsm_marginals_2 <- list(mu = ep_nsm_marginals$mu[c(1:(L*Q), L*Q + P + 1, (L*Q + 1):(L*Q + P))],
                           Sigma = ep_nsm_marginals$Sigma[c(1:(L*Q), L*Q + P + 1, (L*Q + 1):(L*Q + P))])

ep_nsm_samples <- ep_nsm_get_samples(N, P, L, Q, ep_nsm_res$mu_dot, ep_nsm_res$Sigma_dot, n_eval_samples)
ep_nsm_samples_2 <- ep_nsm_samples[, c(1:(L*Q), L*Q + P + 1, (L*Q + 1):(L*Q + P), (L*Q + P + 1 + 1):(L*Q + P + 1 + 0.5*Q*(Q + 1)))]

## INLA
df <- as.data.frame(cbind(y, X, Z_tilde, ll))
colnames(df) <- c("y", paste0("X", 1:P), paste0("Z", 1:Q), "ll")
Psi_Sigma_inv <- solve(Psi_Sigma)

for (i in setdiff(1:Q, 1)) {
  df[, paste0("ll_Z", i)] <- ll + (i - 1)*L
}

inla_latent_main <- paste0("f(ll, model = 'iid", Q, "d', n = L*Q, hyper = list(theta1 = list(prior = 'wishart", Q, "d', param = c(nu_Sigma, ",
                           paste(paste0("Psi_Sigma_inv[", c(paste0(1:Q, ", ", 1:Q), unlist(lapply(setdiff(1:Q, Q), function(i) paste0(i, ", ", (i + 1):Q)))), "]"), collapse = ", "),"))))")

inla_latent_copies <- if (Q > 1) paste0(" + ", paste0("f(ll_Z", 2:Q, ", Z", 2:Q, ", copy = 'll')", collapse = " + ")) else character(0)

inla_res <- inla(as.formula(paste0("y ~ 0 + ", inla_latent_main, inla_latent_copies, " + ", paste0("X", 1:P, collapse = " + "))),
                 family = "zeroinflatedpoisson1",
                 offset = o,
                 control.family = list(hyper = list(prob = list(prior = "normal", param = c(mu_lambda, 1/Sigma_lambda)))),
                 control.fixed = list(prec = 1/sigma_2_beta, prec.intercept = 1/sigma_2_beta),
                 control.compute = list(config = T),
                 data = df,
                 num.threads = inla_threads)

select_list <- rep(list(0), 1 + P)
names(select_list) <- c("ll", paste0("X", 1:P))

inla_samples_raw <- inla.posterior.sample(n_eval_samples, inla_res,
                                          selection = select_list,
                                          num.threads = inla_threads) |> transpose()

inla_latent_samples <- t(do.call(cbind, inla_samples_raw$latent))
inla_hyperpar_samples <- do.call(cbind, lapply(transpose(inla_samples_raw$hyperpar), as.numeric))
inla_hyperpar_names <- colnames(inla_hyperpar_samples)

inla_u_inds <- c(matrix(1:(L*Q), nrow = Q, byrow = T))
inla_beta_inds <- (L*Q + 1):(L*Q + P)

inla_lambda_samples <- qlogis(inla_hyperpar_samples[, 1])

inla_Sigma_upper_samples <- matrix(0, nrow = n_eval_samples, ncol = 0.5*Q*(Q + 1))
for (j in 1:Q) {
  for (i in 1:j) {
    upper_ind <- 0.5*j*(j - 1) + i
    if (i == j) {
      inla_Sigma_upper_samples[, upper_ind] <- 1/inla_hyperpar_samples[, 1 + i]
    } else {
      rho_ind <- grep(paste0(i, ":", j), inla_hyperpar_names)
      inla_Sigma_upper_samples[, upper_ind] <- inla_hyperpar_samples[, rho_ind]/sqrt(inla_hyperpar_samples[, 1 + i]*inla_hyperpar_samples[, 1 + j])
    }
  }
}

inla_samples <- cbind(inla_latent_samples[, inla_u_inds], inla_lambda_samples, inla_latent_samples[, inla_beta_inds], inla_Sigma_upper_samples)

## GVB
write.matrix(y, file = "gvb_data/y.csv", sep = ",")
write.matrix(o, file = "gvb_data/o.csv", sep = ",")
write.matrix(X, file = "gvb_data/X.csv", sep = ",")
write.matrix(unname(Z_tilde), file = "gvb_data/Z_tilde.csv", sep = ",")
write.matrix(ll, file = "gvb_data/ll.csv", sep = ",")
write.matrix(nu_Sigma, file = "gvb_data/nu_Sigma.csv", sep = ",")
write.matrix(Psi_Sigma, file = "gvb_data/Psi_Sigma.csv", sep = ",")
write.matrix(mu_lambda, file = "gvb_data/mu_lambda.csv", sep = ",")
write.matrix(Sigma_lambda, file = "gvb_data/Sigma_lambda.csv", sep = ",")
write.matrix(mu_beta, file = "gvb_data/mu_beta.csv", sep = ",")
write.matrix(Sigma_beta, file = "gvb_data/Sigma_beta.csv", sep = ",")
write.matrix(n_eval_samples, file = "gvb_data/n_eval_samples.csv", sep = ",")

system(paste(julia_path, "zip/methods/gvb.jl full"))

gvb_marginals_matrix <- unname(as.matrix(read.csv("gvb_data/marginals.csv", header = F)))
gvb_marginals <- list(mu = gvb_marginals_matrix[, 1], Sigma = gvb_marginals_matrix[, 2])
gvb_samples <- unname(as.matrix(read.csv("gvb_data/samples.csv", header = F)))
