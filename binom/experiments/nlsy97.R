
# Experiments for the NLSY97 dataset
# Mixed-effects binomial regression

set.seed(1)

source("setup.R")
source("binom/methods/ep_nsm.R")
source("binom/methods/dep/dep.R")

sourceCpp("binom/methods/ep.cpp")
sourceCpp("binom/methods/ep_nsm.cpp")
sourceCpp("binom/methods/dep/dep_central.cpp")
sourceCpp("binom/methods/dep/dep_site.cpp")

mcmc_tilted_s <- suppressMessages(cmdstan_model("binom/methods/tilted_s.stan", stanc_options = list("O1")))
mcmc_tilted_g <- suppressMessages(cmdstan_model("binom/methods/tilted_g.stan", stanc_options = list("O1")))

nlsy97_raw <- read.csv("data/nlsy97.csv") |> clean_names()

nlsy97_cleaned <- nlsy97_raw |> 
  rename(pubid = r0000100, b_year = r0536402, sex = r0536300, ethnicity = r1482600, 
         m_age = r1200200, f_grade = r1302400, m_grade = r1302500, p_health = r0607900, p_health_limit = r0608000, area = r1217500,
         peers_drunk = r0070500, peers_smoke = r0070400, peers_drugs = r0071000, 
         anxious = t3162503, critical = t3162501, dependable = t3162502, extraverted = t3162500,
         god = s0919700, pray = s0919800, life_rating = t3162400, 
         health_2002 = s1225000, health_2007 = t1049500, health_2009 = t4562200, health_2010 = t6206400, health_2011 = t7703800, health_2015 = u1096500, health_2017 = u2962600,
         sleep_2002 = s1225600, sleep_2007 = t1050100, sleep_2009 = t4565600, sleep_2010 =	t6209800, sleep_2011 = t7707200, sleep_2015 = u1099900, sleep_2017 = u2963000,
         income_2002 = s1055800, income_2007 = t0889800, income_2009 = t4406000, income_2010 = t6055500, income_2011 = t7545600, income_2015 = u0956900, income_2017 = u2857200) |> 
  dplyr::select(pubid, b_year, sex, ethnicity, 
                m_age, f_grade, m_grade, p_health, p_health_limit, area,
                peers_drunk, peers_smoke, peers_drugs,
                anxious, critical, dependable, extraverted,
                god, pray, life_rating,
                health_2002, health_2007, health_2009, health_2010, health_2011, health_2015, health_2017,
                sleep_2002, sleep_2007, sleep_2009, sleep_2010, sleep_2011, sleep_2015, sleep_2017,
                income_2002, income_2007, income_2009, income_2010, income_2011, income_2015, income_2017) |> 
  pivot_longer(cols = health_2002:income_2017) |> 
  separate(name, c("outcome", "year"), "_") |> 
  pivot_wider(names_from = "outcome", values_from = "value") |> 
  mutate(income = ifelse(income == -4, 0, income)) |> 
  mutate(across(everything(), function(x) replace(x, which(x < 0), NA))) |> 
  drop_na() |> 
  filter(ethnicity != 3, f_grade != 95, m_grade != 95) |> 
  mutate(pubid = as.numeric(pubid),
         b_year = as.numeric(b_year),
         sex = ifelse(sex == 1, "male", "female"),
         ethnicity = case_when(ethnicity == 1 ~ "black", ethnicity == 2 ~ "hispanic", T ~ "other"),
         m_age = as.numeric(m_age),
         f_grade = case_when(f_grade %in% 6:12 ~ "middle_high", f_grade %in% 13:16 ~ "undergrad", f_grade %in% 17:20 ~ "postgrad", T ~ "elementary"),
         m_grade = case_when(m_grade %in% 6:12 ~ "middle_high", m_grade %in% 13:16 ~ "undergrad", m_grade %in% 17:20 ~ "postgrad", T ~ "elementary"),
         p_health = as.character(p_health),
         p_health_limit = ifelse(p_health_limit == 1, "yes", "no"),
         area = case_when(area == 1 ~ "urban", area == 2 ~ "unknown", T ~ "rural"),
         peers_drunk = case_when(peers_drunk == 2 ~ "25", peers_drunk == 3 ~ "50", peers_drunk == 4 ~ "75", peers_drunk == 5 ~ "100", T ~ "0"),
         peers_smoke = case_when(peers_smoke == 2 ~ "25", peers_smoke == 3 ~ "50", peers_smoke == 4 ~ "75", peers_smoke == 5 ~ "100", T ~ "0"),
         peers_drugs = case_when(peers_drugs == 2 ~ "25", peers_drugs == 3 ~ "50", peers_drugs == 4 ~ "75", peers_drugs == 5 ~ "100", T ~ "0"),
         anxious = case_when(anxious == 3 ~ "dis_less", anxious == 4 ~ "neutral", anxious == 5 ~ "agr_less", anxious %in% 6:7 ~ "agr_more", T ~ "dis_more"),
         critical = case_when(critical == 3 ~ "dis_less", critical == 4 ~ "neutral", critical == 5 ~ "agr_less", critical %in% 6:7 ~ "agr_more", T ~ "dis_more"),
         dependable = case_when(dependable == 3 ~ "dis_less", dependable == 4 ~ "neutral", dependable == 5 ~ "agr_less", dependable %in% 6:7 ~ "agr_more", T ~ "dis_more"),
         extraverted = case_when(extraverted == 3 ~ "dis_less", extraverted == 4 ~ "neutral", extraverted == 5 ~ "agr_less", extraverted %in% 6:7 ~ "agr_more", T ~ "dis_more"),
         god = ifelse(god == 1, "yes", "no"),
         pray = ifelse(pray == 1, "yes", "no"),
         life_rating = case_when(life_rating %in% 5:6 ~ "neutral", life_rating %in% 7:8 ~ "better", life_rating %in% 9:10 ~ "best", T ~ "worse"),
         year = as.numeric(year),
         health_best = ifelse(health %in% 1:2, 1, 0),
         sleep = as.numeric(sleep),
         income = as.numeric(income)) |> 
  mutate(sex = factor(sex, levels = c("female", "male")),
         ethnicity = factor(ethnicity, levels = c("other", "black", "hispanic")),
         f_grade = factor(f_grade, levels = c("elementary", "middle_high", "undergrad", "postgrad")),
         m_grade = factor(m_grade, levels = c("elementary", "middle_high", "undergrad", "postgrad")),
         p_health = factor(p_health, levels = c("1", "2", "3", "4", "5")),
         p_health_limit = factor(p_health_limit, levels = c("no", "yes")),
         area = factor(area, levels = c("rural", "urban", "unknown")),
         peers_drunk = factor(peers_drunk, levels = c("0", "25", "50", "75", "100")),
         peers_smoke = factor(peers_smoke, levels = c("0", "25", "50", "75", "100")),
         peers_drugs = factor(peers_drugs, levels = c("0", "25", "50", "75", "100")),
         anxious = factor(anxious, levels = c("dis_more", "dis_less", "neutral", "agr_less", "agr_more")),
         critical = factor(critical, levels = c("dis_more", "dis_less", "neutral", "agr_less", "agr_more")),
         dependable = factor(dependable, levels = c("dis_more", "dis_less", "neutral", "agr_less", "agr_more")),
         extraverted = factor(extraverted, levels = c("dis_more", "dis_less", "neutral", "agr_less", "agr_more")),
         god = factor(god, levels = c("no", "yes")),
         pray = factor(pray, levels = c("no", "yes")),
         life_rating = factor(life_rating, levels = c("worse", "neutral", "better", "best"))) |> 
  dplyr::select(health_best, pubid, b_year, sex, ethnicity, 
                m_age, f_grade, m_grade, p_health, p_health_limit, area, 
                peers_drunk, peers_smoke, peers_drugs, 
                anxious, critical, dependable, extraverted,
                god, pray, life_rating,
                year, sleep, income) |> 
  group_by(pubid) |> 
  filter(n() >= 3) |> 
  ungroup() |> 
  mutate(pubid = as.numeric(as.factor(pubid))) |> 
  rename(id = pubid)

model_matrix <- model.matrix(health_best ~ b_year + sex + ethnicity +
                               m_age + f_grade + m_grade + p_health + p_health_limit + area +
                               peers_drunk + peers_smoke + peers_drugs +
                               anxious + critical + dependable + extraverted +
                               god + pray + life_rating + year +
                               ethnicity:peers_drunk + ethnicity:peers_smoke + ethnicity:peers_drugs +
                               ethnicity:anxious + ethnicity:critical + ethnicity:dependable + ethnicity:extraverted +
                               anxious:critical + anxious:dependable + anxious:extraverted + critical:dependable + critical:extraverted + dependable:extraverted,
                             data = nlsy97_cleaned)

X <- model_matrix[, -1] |> 
  apply(2, function(x) as.numeric(scale(x))) %>%
  cbind(1, .) |> 
  unname()

Z_tilde <- nlsy97_cleaned[, c("sleep", "income")] |> 
  apply(2, function(x) as.numeric(scale(x))) %>%
  cbind(1, .) |> 
  unname()

N <- nrow(X)
P <- ncol(X)
L <- length(unique(nlsy97_cleaned$id))
Q <- ncol(Z_tilde)

y <- nlsy97_cleaned$health_best
aleph <- rep(1, N)
ll <- nlsy97_cleaned$id

nu_Sigma <- Q + 2
Psi_Sigma <- diag(Q)
sigma_2_beta <- 10000
mu_beta <- numeric(P)
Sigma_beta <- sigma_2_beta*diag(P)

## MCMC
# mcmc <- cmdstan_model("binom/methods/mcmc.stan", stanc_options = list("O1"))
# stan_res <- mcmc$sample(data = list(N = N, P = P, L = L, Q = Q, y = y, aleph = aleph, X = X, Z_tilde = Z_tilde, ll = ll,
#                                     nu_Sigma = nu_Sigma,
#                                     Psi_Sigma = Psi_Sigma,
#                                     mu_beta = mu_beta,
#                                     Sigma_beta = Sigma_beta), 
#                         seed = 1, 
#                         chains = mcmc_chains, 
#                         parallel_chains = mcmc_chains,
#                         iter_sampling = mcmc_iter,
#                         iter_warmup = mcmc_warmup,
#                         max_treedepth = max_treedepth,
#                         init = 0,
#                         refresh = 1)

## EP
ep_start_time <- proc.time()

ep_res <- ep(N, P, L, Q, y, aleph, X, Z_tilde, ll - 1,
             nu_Sigma, Psi_Sigma, mu_beta, Sigma_beta,
             0, 1, rep(0, Q), diag(Q), Q + 2, diag(Q),
             1, 0.8, 100, 100,
             0.05, 0.05, 20, 5, T)

ep_marginals <- ep_get_marginals(N, P, L, Q, ep_res$B_11, ep_res$d_1, ep_res$d_2, ep_res$B_12_til, ep_res$d_1_til, ep_res$S_inv)
ep_samples <- ep_get_samples(N, P, L, Q, ep_res$B_11, ep_res$d_1, ep_res$d_2, ep_res$B_12_til, ep_res$d_1_til, ep_res$S, ep_res$nu_dot, ep_res$Psi_dot, n_eval_samples)

ep_time <- proc.time() - ep_start_time

## DEP
cl <- makeCluster(n_proc)
if (.Platform$OS.type != "windows") cluster_eval_res <- clusterEvalQ(cl, {.libPaths(c(.libPaths(), "r_packages/")); options(rcpp.cache.dir = "rcpp_cache/")})
cluster_eval_res <- clusterEvalQ(cl, Rcpp::sourceCpp("binom/methods/dep/dep_site.cpp"))

dep_start_time <- proc.time()

dep_res <- dep(N, P, L, Q, y, aleph, X, Z_tilde, ll,
               nu_Sigma, Psi_Sigma, mu_beta, Sigma_beta,
               0, 1, rep(0, Q), diag(Q), Q + 2, diag(Q),
               1, 0.8, 100, 100,
               0.05, 0.05, 20, 5, cl, T)

dep_marginals <- ep_get_marginals(N, P, L, Q, dep_res$B_11, dep_res$d_1, dep_res$d_2, dep_res$B_12_til, dep_res$d_1_til, dep_res$S_inv)
dep_samples <- ep_get_samples(N, P, L, Q, dep_res$B_11, dep_res$d_1, dep_res$d_2, dep_res$B_12_til, dep_res$d_1_til, dep_res$S, dep_res$nu_dot, dep_res$Psi_dot, n_eval_samples)

dep_time <- proc.time() - dep_start_time

stopCluster(cl)

## INLA
inla_start_time <- proc.time()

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
                 family = "binomial",
                 Ntrials = aleph,
                 control.family = list(link = "probit"),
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

inla_Sigma_upper_samples <- matrix(0, nrow = n_eval_samples, ncol = 0.5*Q*(Q + 1))
for (j in 1:Q) {
  for (i in 1:j) {
    upper_ind <- 0.5*j*(j - 1) + i
    if (i == j) {
      inla_Sigma_upper_samples[, upper_ind] <- 1/inla_hyperpar_samples[, i]
    } else {
      rho_ind <- grep(paste0(i, ":", j), inla_hyperpar_names)
      inla_Sigma_upper_samples[, upper_ind] <- inla_hyperpar_samples[, rho_ind]/sqrt(inla_hyperpar_samples[, i]*inla_hyperpar_samples[, j])
    }
  }
}

inla_samples <- cbind(inla_latent_samples[, c(inla_u_inds, inla_beta_inds)], inla_Sigma_upper_samples)

inla_time <- proc.time() - inla_start_time

## GVB
# write.matrix(y, file = "gvb_data/y.csv", sep = ",")
# write.matrix(aleph, file = "gvb_data/aleph.csv", sep = ",")
# write.matrix(X, file = "gvb_data/X.csv", sep = ",")
# write.matrix(unname(Z_tilde), file = "gvb_data/Z_tilde.csv", sep = ",")
# write.matrix(ll, file = "gvb_data/ll.csv", sep = ",")
# write.matrix(nu_Sigma, file = "gvb_data/nu_Sigma.csv", sep = ",")
# write.matrix(Psi_Sigma, file = "gvb_data/Psi_Sigma.csv", sep = ",")
# write.matrix(mu_beta, file = "gvb_data/mu_beta.csv", sep = ",")
# write.matrix(Sigma_beta, file = "gvb_data/Sigma_beta.csv", sep = ",")
# write.matrix(n_eval_samples, file = "gvb_data/n_eval_samples.csv", sep = ",")
# 
# system(paste(julia_path, "binom/methods/gvb.jl full"))
# 
# gvb_marginals_matrix <- unname(as.matrix(read.csv("gvb_data/marginals.csv", header = F)))
# gvb_marginals <- list(mu = gvb_marginals_matrix[, 1], Sigma = gvb_marginals_matrix[, 2])
# gvb_samples <- unname(as.matrix(read.csv("gvb_data/samples.csv", header = F)))

## Accuracy
u_inds <- 1:(L*Q)
beta_inds <- (L*Q + 1):(L*Q + P)
Sigma_inds <- (L*Q + P + 1):(L*Q + P + 0.5*Q*(Q + 1))

dep_mu <- colMeans(dep_samples)
dep_sd <- apply(dep_samples, 2, sd)
inla_mu <- colMeans(inla_samples)
inla_sd <- apply(inla_samples, 2, sd)

dep_mu_dev <- (dep_mu - inla_mu)/inla_sd
dep_sd_dev <- dep_sd/inla_sd

dep_mu_abs_dev <- abs(dep_mu_dev)
dep_sd_abs_dev <- ifelse(dep_sd_dev < 1, 1/dep_sd_dev, dep_sd_dev)

mu_df <- data.frame(theta_Sigma = mean(dep_mu_dev),
                    u = mean(dep_mu_dev[u_inds]),
                    beta = mean(dep_mu_dev[beta_inds]),
                    Sigma = mean(dep_mu_dev[Sigma_inds])) |> 
  mutate_if(is.numeric, function(x) round(x, 2))

abs_mu_df <- data.frame(theta_Sigma = mean(dep_mu_abs_dev),
                        u = mean(dep_mu_abs_dev[u_inds]),
                        beta = mean(dep_mu_abs_dev[beta_inds]),
                        Sigma = mean(dep_mu_abs_dev[Sigma_inds])) |> 
  mutate_if(is.numeric, function(x) round(x, 2))

sd_df <- data.frame(theta_Sigma = g_mean(dep_sd_dev),
                    u = g_mean(dep_sd_dev[u_inds]),
                    beta = g_mean(dep_sd_dev[beta_inds]),
                    Sigma = g_mean(dep_sd_dev[Sigma_inds])) |> 
  mutate_if(is.numeric, function(x) round(x, 2))

abs_sd_df <- data.frame(theta_Sigma = g_mean(dep_sd_abs_dev),
                        u = g_mean(dep_sd_abs_dev[u_inds]),
                        beta = g_mean(dep_sd_abs_dev[beta_inds]),
                        Sigma = g_mean(dep_sd_abs_dev[Sigma_inds])) |> 
  mutate_if(is.numeric, function(x) round(x, 2))

mmd_df <- data.frame(theta_Sigma = kmmd(dep_samples, inla_samples, kernel = "vanilladot")@mmdstats[2],
                     u = kmmd(dep_samples[, u_inds, drop = F], inla_samples[, u_inds, drop = F], kernel = "vanilladot")@mmdstats[2],
                     beta = kmmd(dep_samples[, beta_inds, drop = F], inla_samples[, beta_inds, drop = F], kernel = "vanilladot")@mmdstats[2],
                     Sigma = kmmd(dep_samples[, Sigma_inds, drop = F], inla_samples[, Sigma_inds, drop = F], kernel = "vanilladot")@mmdstats[2]) |> 
  mutate_if(is.numeric, function(x) round(1000*pmax(x, 0), 1))

save(mu_df, abs_mu_df, sd_df, abs_sd_df, mmd_df, file = paste0("binom/results/nlsy97_accuracy.RData"))

## Time
time_df <- data.frame(method = c("ep", "dep", "inla"),
                      sec = c(ep_time[["elapsed"]], dep_time[["elapsed"]], inla_time[["elapsed"]]))

save(time_df, file = paste0("binom/results/nlsy97_time.RData"))

## Marginal
### u marginal
u_plot_df_list <- vector("list", length = 6)

for (i in 1:6) {
  inla_u_marginals_matrix <- inla_res$marginals.random[["ll"]][[inla_u_inds[i]]]
  
  u_plot_df <- data.frame(x = inla_u_marginals_matrix[, "x"],
                          dep = dnorm(inla_u_marginals_matrix[, "x"], dep_marginals$mu[i], sqrt(dep_marginals$Sigma[i])),
                          inla = inla_u_marginals_matrix[, "y"]) |> 
    pivot_longer(c("dep", "inla"), names_to = "method", values_to = "y") |> 
    mutate(i = i)
  
  u_plot_df_list[[i]] <- u_plot_df
}

u_plot_cdf <- do.call(rbind, u_plot_df_list)

u_plot <- ggplot() +
  geom_line(u_plot_cdf, mapping = aes(x = x, y = y, colour = method), linewidth = 1, alpha = 0.6) +
  scale_colour_manual(values = c("dep" = "blue", "inla" = "red"),
                      labels = c("dep" = "EP-S", "inla" = "INLA")) +
  facet_wrap(~i, nrow = 2, scales = "free", labeller = as_labeller(c("1" = "u_1", "2" = "u_2", "3" = "u_3",
                                                                     "4" = "u_4", "5" = "u_5", "6" = "u_6"))) +
  labs(x = "x", y = "p(x)", colour = "Method") +
  theme_bw() +
  theme(text = element_text(size = 9.5),
        legend.position = "top",
        strip.background = element_blank(),
        plot.margin = unit(c(0, 0.2, 0, 0), "cm"))

ggsave(paste0("binom/marginal_plots/nlsy97_u.png"), u_plot, width = 12, height = 9, units = "cm", dpi = 300)

## beta marginal
beta_plot_df_list <- vector("list", length = 6)

for (i in 1:6) {
  x <- seq(from = dep_marginals$mu[L*Q + i] - 2*plot_mult*sqrt(dep_marginals$Sigma[L*Q + i]),
           to = dep_marginals$mu[L*Q + i] + 2*plot_mult*sqrt(dep_marginals$Sigma[L*Q + i]),
           length = plot_n)
  
  inla_beta_marginals_matrix <- inla_res$marginals.fixed[[i]]
  
  beta_plot_df <- data.frame(x = x,
                             dep = dnorm(x, dep_marginals$mu[L*Q + i], sqrt(dep_marginals$Sigma[L*Q + i])),
                             inla = approx(inla_beta_marginals_matrix[, "x"], inla_beta_marginals_matrix[, "y"], x, rule = 2)$y) |> 
    pivot_longer(c("dep", "inla"), names_to = "method", values_to = "y") |> 
    mutate(i = i)
  
  beta_plot_df_list[[i]] <- beta_plot_df
}

beta_plot_cdf <- do.call(rbind, beta_plot_df_list)

beta_plot <- ggplot() +
  geom_line(beta_plot_cdf, mapping = aes(x = x, y = y, colour = method), linewidth = 1, alpha = 0.6) +
  scale_colour_manual(values = c("dep" = "blue", "inla" = "red"),
                      labels = c("dep" = "EP-S", "inla" = "INLA")) +
  facet_wrap(~i, nrow = 2, scales = "free", labeller = as_labeller(c("1" = "β_1", "2" = "β_2", "3" = "β_3",
                                                                     "4" = "β_4", "5" = "β_5", "6" = "β_6"))) +
  labs(x = "x", y = "p(x)", colour = "Method") +
  theme_bw() +
  theme(text = element_text(size = 9.5),
        legend.position = "top",
        strip.background = element_blank(),
        plot.margin = unit(c(0, 0.2, 0, 0), "cm"))

ggsave(paste0("binom/marginal_plots/nlsy97_beta.png"), beta_plot, width = 12, height = 9, units = "cm", dpi = 300)

## Sigma marginal
Sigma_plot_df_list <- vector("list", length = 6)
Sigma_inla_plot_df_list <- vector("list", length = 6)

for (i in 1:6) {
  dep_Sigma_density_res <- density(dep_samples[, L*Q + P + i],
                                   from = inla_mu[L*Q + P + i] - 2*plot_mult*inla_sd[L*Q + P + i],
                                   to = inla_mu[L*Q + P + i] + 2*plot_mult*inla_sd[L*Q + P + i],
                                   n = plot_n)
  
  Sigma_plot_df <- data.frame(x = dep_Sigma_density_res$x,
                              dep = dep_Sigma_density_res$y) |> 
    pivot_longer("dep", names_to = "method", values_to = "y") |> 
    mutate(i = i)
  
  Sigma_inla_plot_df <- data.frame(sample = inla_samples[, L*Q + P + i], component = "Sigma") |> mutate(i = i)
  
  Sigma_plot_df_list[[i]] <- Sigma_plot_df
  Sigma_inla_plot_df_list[[i]] <- Sigma_inla_plot_df
}

Sigma_plot_cdf <- do.call(rbind, Sigma_plot_df_list)
Sigma_inla_plot_cdf <- do.call(rbind, Sigma_inla_plot_df_list)

Sigma_plot <- ggplot() +
  geom_histogram(Sigma_inla_plot_cdf, mapping = aes(x = sample, y = after_stat(density)), bins = 30, fill = "red", alpha = 0.4) +
  geom_line(Sigma_plot_cdf, mapping = aes(x = x, y = y, colour = method), linewidth = 1, alpha = 0.6, colour = "blue") +
  facet_wrap(~i, nrow = 2, scales = "free", labeller = as_labeller(c("1" = "Σ_11", "2" = "Σ_12", "3" = "Σ_13",
                                                                     "4" = "Σ_22", "5" = "Σ_23", "6" = "Σ_33"))) +
  labs(x = "x", y = "p(x)", colour = "Method") +
  theme_bw() +
  theme(text = element_text(size = 7.5),
        legend.position = "top",
        strip.background = element_blank(),
        plot.margin = unit(c(0, 0.2, 0, 0), "cm"))

ggsave(paste0("binom/marginal_plots/nlsy97_Sigma.png"), Sigma_plot, width = 12, height = 9, units = "cm", dpi = 300)
