
# Experiments for the Owl dataset (Q = 1)
# Mixed-effects ZIP regression

set.seed(1)
dataset <- "owl_1"

source("setup.R")
source("zip/methods/ep_nsm.R")

sourceCpp("zip/methods/ep.cpp")
sourceCpp("zip/methods/ep_nsm.cpp")

mcmc_tilted_s <- suppressMessages(cmdstan_model("binom/methods/tilted_s.stan", stanc_options = list("O1")))
mcmc_tilted_g <- suppressMessages(cmdstan_model("binom/methods/tilted_g.stan", stanc_options = list("O1")))

library(glmmTMB)
data(Owls)
owl <- Owls |> clean_names()
owl$nest <- as.numeric(owl$nest)
owl$food_treatment <- ifelse(owl$food_treatment == "Satiated", 1, 0)
owl$sex_parent <- ifelse(owl$sex_parent == "Female", 1, 0)
owl$sp_ft <- owl$sex_parent*owl$food_treatment
owl$sp_at <- owl$sex_parent*owl$arrival_time

owl$sex_parent <- scale(owl$sex_parent)
owl$food_treatment <- scale(owl$food_treatment)
owl$arrival_time <- scale(owl$arrival_time)
owl$sp_ft <- scale(owl$sp_ft)
owl$sp_at <- scale(owl$sp_at)

N <- nrow(owl)
P <- 6
L <- length(unique(owl$nest))
Q <- 1

y <- owl$sibling_negotiation
o <- owl$log_brood_size
X <- cbind(1, unname(as.matrix(owl[, c("sex_parent", "food_treatment", "arrival_time", "sp_ft", "sp_at")])))
Z_tilde <- as.matrix(rep(1, N))
ll <- owl$nest

nu_Sigma <- Q + 2
Psi_Sigma <- diag(Q)
mu_lambda <- 0
Sigma_lambda <- 10000
sigma_2_beta <- 10000
mu_beta <- numeric(P)
Sigma_beta <- sigma_2_beta*diag(P)

source("zip/modules/approx.R")
source("zip/modules/accuracy.R")
source("zip/modules/time.R")
source("zip/modules/marginal.R")
