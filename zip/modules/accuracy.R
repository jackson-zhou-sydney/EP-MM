
# Evaluate accuracy for mixed-effects ZIP regression

set.seed(1)

u_inds <- 1:(L*Q)
lambda_ind <- L*Q + 1
beta_inds <- (L*Q + 2):(L*Q + 1 + P)
Sigma_inds <- (L*Q + 1 + P + 1):(L*Q + 1 + P + 0.5*Q*(Q + 1))

diag_mcmc_sd <- sqrt(diag(mcmc_Sigma))

ep_mu <- colMeans(ep_samples)
ep_sd <- apply(ep_samples, 2, sd)
ep_nsm_mu <- colMeans(ep_nsm_samples_2)
ep_nsm_sd <- apply(ep_nsm_samples_2, 2, sd)
inla_mu <- colMeans(inla_samples)
inla_sd <- apply(inla_samples, 2, sd)
gvb_mu <- colMeans(gvb_samples)
gvb_sd <- apply(gvb_samples, 2, sd)

ep_mu_dev <- (ep_mu - mcmc_mu)/diag_mcmc_sd
ep_sd_dev <- ep_sd/diag_mcmc_sd
ep_nsm_mu_dev <- (ep_nsm_mu - mcmc_mu)/diag_mcmc_sd
ep_nsm_sd_dev <- ep_nsm_sd/diag_mcmc_sd
inla_mu_dev <- (inla_mu - mcmc_mu)/diag_mcmc_sd
inla_sd_dev <- inla_sd/diag_mcmc_sd
gvb_mu_dev <- (gvb_mu - mcmc_mu)/diag_mcmc_sd
gvb_sd_dev <- gvb_sd/diag_mcmc_sd

ep_mu_abs_dev <- abs(ep_mu_dev)
ep_sd_abs_dev <- ifelse(ep_sd_dev < 1, 1/ep_sd_dev, ep_sd_dev)
ep_nsm_mu_abs_dev <- abs(ep_nsm_mu_dev)
ep_nsm_sd_abs_dev <- ifelse(ep_nsm_sd_dev < 1, 1/ep_nsm_sd_dev, ep_nsm_sd_dev)
inla_mu_abs_dev <- abs(inla_mu_dev)
inla_sd_abs_dev <- ifelse(inla_sd_dev < 1, 1/inla_sd_dev, inla_sd_dev)
gvb_mu_abs_dev <- abs(gvb_mu_dev)
gvb_sd_abs_dev <- ifelse(gvb_sd_dev < 1, 1/gvb_sd_dev, gvb_sd_dev)

mu_df <- data.frame(method = c("ep", "ep_nsm", "inla", "gvb"),
                    theta_Sigma = c(mean(ep_mu_dev), mean(ep_nsm_mu_dev), mean(inla_mu_dev), mean(gvb_mu_dev)),
                    u = c(mean(ep_mu_dev[u_inds]), mean(ep_nsm_mu_dev[u_inds]), mean(inla_mu_dev[u_inds]), mean(gvb_mu_dev[u_inds])),
                    lambda = c(mean(ep_mu_dev[lambda_ind]), mean(ep_nsm_mu_dev[lambda_ind]), mean(inla_mu_dev[lambda_ind]), mean(gvb_mu_dev[lambda_ind])),
                    beta = c(mean(ep_mu_dev[beta_inds]), mean(ep_nsm_mu_dev[beta_inds]), mean(inla_mu_dev[beta_inds]), mean(gvb_mu_dev[beta_inds])),
                    Sigma = c(mean(ep_mu_dev[Sigma_inds]), mean(ep_nsm_mu_dev[Sigma_inds]), mean(inla_mu_dev[Sigma_inds]), mean(gvb_mu_dev[Sigma_inds]))) |> 
  mutate_if(is.numeric, function(x) round(x, 2))

abs_mu_df <- data.frame(method = c("ep", "ep_nsm", "inla", "gvb"),
                        theta_Sigma = c(mean(ep_mu_abs_dev), mean(ep_nsm_mu_abs_dev), mean(inla_mu_abs_dev), mean(gvb_mu_abs_dev)),
                        u = c(mean(ep_mu_abs_dev[u_inds]), mean(ep_nsm_mu_abs_dev[u_inds]), mean(inla_mu_abs_dev[u_inds]), mean(gvb_mu_abs_dev[u_inds])),
                        lambda = c(mean(ep_mu_abs_dev[lambda_ind]), mean(ep_nsm_mu_abs_dev[lambda_ind]), mean(inla_mu_abs_dev[lambda_ind]), mean(gvb_mu_abs_dev[lambda_ind])),
                        beta = c(mean(ep_mu_abs_dev[beta_inds]), mean(ep_nsm_mu_abs_dev[beta_inds]), mean(inla_mu_abs_dev[beta_inds]), mean(gvb_mu_abs_dev[beta_inds])),
                        Sigma = c(mean(ep_mu_abs_dev[Sigma_inds]), mean(ep_nsm_mu_abs_dev[Sigma_inds]), mean(inla_mu_abs_dev[Sigma_inds]), mean(gvb_mu_abs_dev[Sigma_inds]))) |> 
  mutate_if(is.numeric, function(x) round(x, 2))

sd_df <- data.frame(method = c("ep", "ep_nsm", "inla", "gvb"),
                    theta_Sigma = c(g_mean(ep_sd_dev), g_mean(ep_nsm_sd_dev), g_mean(inla_sd_dev), g_mean(gvb_sd_dev)),
                    u = c(g_mean(ep_sd_dev[u_inds]), g_mean(ep_nsm_sd_dev[u_inds]), g_mean(inla_sd_dev[u_inds]), g_mean(gvb_sd_dev[u_inds])),
                    lambda = c(g_mean(ep_sd_dev[lambda_ind]), g_mean(ep_nsm_sd_dev[lambda_ind]), g_mean(inla_sd_dev[lambda_ind]), g_mean(gvb_sd_dev[lambda_ind])),
                    beta = c(g_mean(ep_sd_dev[beta_inds]), g_mean(ep_nsm_sd_dev[beta_inds]), g_mean(inla_sd_dev[beta_inds]), g_mean(gvb_sd_dev[beta_inds])),
                    Sigma = c(g_mean(ep_sd_dev[Sigma_inds]), g_mean(ep_nsm_sd_dev[Sigma_inds]), g_mean(inla_sd_dev[Sigma_inds]), g_mean(gvb_sd_dev[Sigma_inds]))) |> 
  mutate_if(is.numeric, function(x) round(x, 2))

abs_sd_df <- data.frame(method = c("ep", "ep_nsm", "inla", "gvb"),
                        theta_Sigma = c(g_mean(ep_sd_abs_dev), g_mean(ep_nsm_sd_abs_dev), g_mean(inla_sd_abs_dev), g_mean(gvb_sd_abs_dev)),
                        u = c(g_mean(ep_sd_abs_dev[u_inds]), g_mean(ep_nsm_sd_abs_dev[u_inds]), g_mean(inla_sd_abs_dev[u_inds]), g_mean(gvb_sd_abs_dev[u_inds])),
                        lambda = c(g_mean(ep_sd_abs_dev[lambda_ind]), g_mean(ep_nsm_sd_abs_dev[lambda_ind]), g_mean(inla_sd_abs_dev[lambda_ind]), g_mean(gvb_sd_abs_dev[lambda_ind])),
                        beta = c(g_mean(ep_sd_abs_dev[beta_inds]), g_mean(ep_nsm_sd_abs_dev[beta_inds]), g_mean(inla_sd_abs_dev[beta_inds]), g_mean(gvb_sd_abs_dev[beta_inds])),
                        Sigma = c(g_mean(ep_sd_abs_dev[Sigma_inds]), g_mean(ep_nsm_sd_abs_dev[Sigma_inds]), g_mean(inla_sd_abs_dev[Sigma_inds]), g_mean(gvb_sd_abs_dev[Sigma_inds]))) |> 
  mutate_if(is.numeric, function(x) round(x, 2))

tail_mcmc_samples <- tail(mcmc_samples, n_eval_samples)

mmd_df <- data.frame(method = c("ep", "ep_nsm", "inla", "gvb"),
                     theta_Sigma = c(kmmd(ep_samples, tail_mcmc_samples, kernel = "vanilladot")@mmdstats[2],
                                     kmmd(ep_nsm_samples_2, tail_mcmc_samples, kernel = "vanilladot")@mmdstats[2],
                                     kmmd(inla_samples, tail_mcmc_samples, kernel = "vanilladot")@mmdstats[2],
                                     kmmd(gvb_samples, tail_mcmc_samples, kernel = "vanilladot")@mmdstats[2]),
                     u = c(kmmd(ep_samples[, u_inds, drop = F], tail_mcmc_samples[, u_inds, drop = F], kernel = "vanilladot")@mmdstats[2],
                           kmmd(ep_nsm_samples_2[, u_inds, drop = F], tail_mcmc_samples[, u_inds, drop = F], kernel = "vanilladot")@mmdstats[2],
                           kmmd(inla_samples[, u_inds, drop = F], tail_mcmc_samples[, u_inds, drop = F], kernel = "vanilladot")@mmdstats[2], 
                           kmmd(gvb_samples[, u_inds, drop = F], tail_mcmc_samples[, u_inds, drop = F], kernel = "vanilladot")@mmdstats[2]),
                     lambda = c(kmmd(ep_samples[, lambda_ind, drop = F], tail_mcmc_samples[, lambda_ind, drop = F], kernel = "vanilladot")@mmdstats[2],
                                kmmd(ep_nsm_samples_2[, lambda_ind, drop = F], tail_mcmc_samples[, lambda_ind, drop = F], kernel = "vanilladot")@mmdstats[2],
                                kmmd(inla_samples[, lambda_ind, drop = F], tail_mcmc_samples[, lambda_ind, drop = F], kernel = "vanilladot")@mmdstats[2], 
                                kmmd(gvb_samples[, lambda_ind, drop = F], tail_mcmc_samples[, lambda_ind, drop = F], kernel = "vanilladot")@mmdstats[2]),
                     beta = c(kmmd(ep_samples[, beta_inds, drop = F], tail_mcmc_samples[, beta_inds, drop = F], kernel = "vanilladot")@mmdstats[2],
                              kmmd(ep_nsm_samples_2[, beta_inds, drop = F], tail_mcmc_samples[, beta_inds, drop = F], kernel = "vanilladot")@mmdstats[2],
                              kmmd(inla_samples[, beta_inds, drop = F], tail_mcmc_samples[, beta_inds, drop = F], kernel = "vanilladot")@mmdstats[2],
                              kmmd(gvb_samples[, beta_inds, drop = F], tail_mcmc_samples[, beta_inds, drop = F], kernel = "vanilladot")@mmdstats[2]),
                     Sigma = c(kmmd(ep_samples[, Sigma_inds, drop = F], tail_mcmc_samples[, Sigma_inds, drop = F], kernel = "vanilladot")@mmdstats[2],
                               kmmd(ep_nsm_samples_2[, Sigma_inds, drop = F], tail_mcmc_samples[, Sigma_inds, drop = F], kernel = "vanilladot")@mmdstats[2],
                               kmmd(inla_samples[, Sigma_inds, drop = F], tail_mcmc_samples[, Sigma_inds, drop = F], kernel = "vanilladot")@mmdstats[2], 
                               kmmd(gvb_samples[, Sigma_inds, drop = F], tail_mcmc_samples[, Sigma_inds, drop = F], kernel = "vanilladot")@mmdstats[2])) |> 
  mutate_if(is.numeric, function(x) round(1000*pmax(x, 0), 1))

save(mu_df, abs_mu_df, sd_df, abs_sd_df, mmd_df, file = paste0("zip/results/", dataset, "_accuracy.RData"))
