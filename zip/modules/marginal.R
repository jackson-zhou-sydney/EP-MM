
# Marginal plot for mixed-effects ZIP regression

set.seed(1)

## u marginal
mcmc_u_density_res <- density(mcmc_samples[, 1],
                              from = mcmc_mu[1] - plot_mult*sqrt(mcmc_Sigma[1, 1]),
                              to = mcmc_mu[1] + plot_mult*sqrt(mcmc_Sigma[1, 1]),
                              n = plot_n)

inla_u_marginals_matrix <- inla_res$marginals.random[["ll"]][[1]]

u_plot_df <- data.frame(x = mcmc_u_density_res$x,
                        mcmc = mcmc_u_density_res$y,
                        ep = dnorm(mcmc_u_density_res$x, ep_marginals$mu[1], sqrt(ep_marginals$Sigma[1])),
                        ep_nsm = dnorm(mcmc_u_density_res$x, ep_nsm_marginals_2$mu[1], sqrt(ep_nsm_marginals_2$Sigma[1])),
                        inla = approx(inla_u_marginals_matrix[, "x"], inla_u_marginals_matrix[, "y"], mcmc_u_density_res$x, rule = 2)$y,
                        gvb = dnorm(mcmc_u_density_res$x, gvb_marginals$mu[1], sqrt(gvb_marginals$Sigma[1]))) |> 
  pivot_longer(c("mcmc", "ep", "ep_nsm", "inla", "gvb"), names_to = "method", values_to = "y") |> 
  mutate(component = "u")

## lambda marginal
mcmc_lambda_density_res <- density(mcmc_samples[, L*Q + 1],
                                   from = mcmc_mu[L*Q + 1] - plot_mult*sqrt(mcmc_Sigma[L*Q + 1, L*Q + 1]),
                                   to = mcmc_mu[L*Q + 1] + plot_mult*sqrt(mcmc_Sigma[L*Q + 1, L*Q + 1]),
                                   n = plot_n)

inla_lambda_marginals_matrix <- inla_res$marginals.hyperpar[[1]]
inla_lambda_transformed_x <- qlogis(inla_lambda_marginals_matrix[, "x"])
inla_lambda_transformed_y <- inla_lambda_marginals_matrix[, "y"]*dlogis(inla_lambda_transformed_x)

lambda_plot_df <- data.frame(x = mcmc_lambda_density_res$x,
                             mcmc = mcmc_lambda_density_res$y,
                             ep = dnorm(mcmc_lambda_density_res$x, ep_marginals$mu[L*Q + 1], sqrt(ep_marginals$Sigma[L*Q + 1])),
                             ep_nsm = dnorm(mcmc_lambda_density_res$x, ep_nsm_marginals_2$mu[L*Q + 1], sqrt(ep_nsm_marginals_2$Sigma[L*Q + 1])),
                             inla = approx(inla_lambda_transformed_x, inla_lambda_transformed_y, mcmc_lambda_density_res$x, rule = 2)$y,
                             gvb = dnorm(mcmc_lambda_density_res$x, gvb_marginals$mu[L*Q + 1], sqrt(gvb_marginals$Sigma[L*Q + 1]))) |> 
  pivot_longer(c("mcmc", "ep", "ep_nsm", "inla", "gvb"), names_to = "method", values_to = "y") |> 
  mutate(component = "lambda")

## beta marginal
mcmc_beta_density_res <- density(mcmc_samples[, L*Q + 2],
                                 from = mcmc_mu[L*Q + 2] - plot_mult*sqrt(mcmc_Sigma[L*Q + 2, L*Q + 2]),
                                 to = mcmc_mu[L*Q + 2] + plot_mult*sqrt(mcmc_Sigma[L*Q + 2, L*Q + 2]),
                                 n = plot_n)

inla_beta_marginals_matrix <- inla_res$marginals.fixed[[1]]

beta_plot_df <- data.frame(x = mcmc_beta_density_res$x,
                           mcmc = mcmc_beta_density_res$y,
                           ep = dnorm(mcmc_beta_density_res$x, ep_marginals$mu[L*Q + 2], sqrt(ep_marginals$Sigma[L*Q + 2])),
                           ep_nsm = dnorm(mcmc_beta_density_res$x, ep_nsm_marginals_2$mu[L*Q + 2], sqrt(ep_nsm_marginals_2$Sigma[L*Q + 2])),
                           inla = approx(inla_beta_marginals_matrix[, "x"], inla_beta_marginals_matrix[, "y"], mcmc_beta_density_res$x, rule = 2)$y,
                           gvb = dnorm(mcmc_beta_density_res$x, gvb_marginals$mu[L*Q + 2], sqrt(gvb_marginals$Sigma[L*Q + 2]))) |> 
  pivot_longer(c("mcmc", "ep", "ep_nsm", "inla", "gvb"), names_to = "method", values_to = "y") |> 
  mutate(component = "beta")

## Sigma marginal
mcmc_Sigma_density_res <- density(mcmc_samples[, L*Q + 1 + P + 1],
                                  from = mcmc_mu[L*Q + 1 + P + 1] - plot_mult*sqrt(mcmc_Sigma[L*Q + 1 + P + 1, L*Q + 1 + P + 1]),
                                  to = mcmc_mu[L*Q + 1 + P + 1] + plot_mult*sqrt(mcmc_Sigma[L*Q + 1 + P + 1, L*Q + 1 + P + 1]),
                                  n = plot_n)

ep_Sigma_density_res <- density(ep_samples[, L*Q + 1 + P + 1],
                                from = mcmc_mu[L*Q + 1 + P + 1] - plot_mult*sqrt(mcmc_Sigma[L*Q + 1 + P + 1, L*Q + 1 + P + 1]),
                                to = mcmc_mu[L*Q + 1 + P + 1] + plot_mult*sqrt(mcmc_Sigma[L*Q + 1 + P + 1, L*Q + 1 + P + 1]),
                                n = plot_n)

ep_nsm_Sigma_density_res <- density(ep_nsm_samples_2[, L*Q + 1 + P + 1],
                                    from = mcmc_mu[L*Q + 1 + P + 1] - plot_mult*sqrt(mcmc_Sigma[L*Q + 1 + P + 1, L*Q + 1 + P + 1]),
                                    to = mcmc_mu[L*Q + 1 + P + 1] + plot_mult*sqrt(mcmc_Sigma[L*Q + 1 + P + 1, L*Q + 1 + P + 1]),
                                    n = plot_n)

gvb_Sigma_density_res <- density(gvb_samples[, L*Q + 1 + P + 1],
                                 from = mcmc_mu[L*Q + 1 + P + 1] - plot_mult*sqrt(mcmc_Sigma[L*Q + 1 + P + 1, L*Q + 1 + P + 1]),
                                 to = mcmc_mu[L*Q + 1 + P + 1] + plot_mult*sqrt(mcmc_Sigma[L*Q + 1 + P + 1, L*Q + 1 + P + 1]),
                                 n = plot_n)

Sigma_plot_df <- data.frame(x = mcmc_Sigma_density_res$x,
                            mcmc = mcmc_Sigma_density_res$y,
                            ep = ep_Sigma_density_res$y,
                            ep_nsm = ep_nsm_Sigma_density_res$y,
                            gvb = gvb_Sigma_density_res$y) |> 
  pivot_longer(c("mcmc", "ep", "ep_nsm", "gvb"), names_to = "method", values_to = "y") |> 
  mutate(component = "Sigma")

Sigma_inla_plot_df <- data.frame(sample = inla_samples[, L*Q + 1 + P + 1], component = "Sigma") |> 
  mutate(component = factor(component, levels = c("u", "lambda", "beta", "Sigma")))

## Marginal plot
combined_plot_df <- rbind(u_plot_df, lambda_plot_df, beta_plot_df, Sigma_plot_df) |> 
  mutate(method = factor(method, levels = c("mcmc", "ep", "ep_nsm", "inla", "gvb")),
         component = factor(component, levels = c("u", "lambda", "beta", "Sigma")))

marginal_plot <- ggplot() +
  geom_histogram(Sigma_inla_plot_df, mapping = aes(x = sample, y = after_stat(density)), bins = 30, fill = "red", alpha = 0.4) +
  geom_line(combined_plot_df, mapping = aes(x = x, y = y, colour = method), linewidth = 1, alpha = 0.6) +
  scale_colour_manual(values = c("mcmc" = "black", "ep" = "blue", "ep_nsm" = "orange", "inla" = "red", "gvb" = "darkgreen"),
                      labels = c("mcmc" = "MCMC", "ep" = "EP", "ep_nsm" = "EP-NSM", "inla" = "INLA", "gvb" = "GVB")) +
  facet_wrap(~component, scales = "free", labeller = as_labeller(c("u" = "u_1", "lambda" = "τ", "beta" = "β_1", "Sigma" = "Σ_11"))) +
  labs(x = "x", y = "p(x)", colour = "Method") +
  theme_bw() +
  theme(text = element_text(size = 9.5),
        legend.position = "top",
        strip.background = element_blank(),
        plot.margin = unit(c(0, 0.2, 0, 0), "cm"))

ggsave(paste0("zip/marginal_plots/", dataset, ".png"), marginal_plot, width = 12, height = 9, units = "cm", dpi = 300)
