
# Experiments for the Toenail dataset
# Mixed-effects binomial regression

set.seed(1)
dataset <- "toenail"

source("setup.R")
source("binom/methods/ep_nsm.R")

sourceCpp("binom/methods/ep.cpp")
sourceCpp("binom/methods/ep_nsm.cpp")

mcmc_tilted_s <- suppressMessages(cmdstan_model("binom/methods/tilted_s.stan", stanc_options = list("O1")))
mcmc_tilted_g <- suppressMessages(cmdstan_model("binom/methods/tilted_g.stan", stanc_options = list("O1")))

data(toenail)
toenail$ID <- as.numeric(as.factor(toenail$ID))
toenail$treatment_month <- toenail$treatment*toenail$month

toenail$treatment <- scale(toenail$treatment)
toenail$month <- scale(toenail$month)
toenail$treatment_month <- scale(toenail$treatment_month)

N <- nrow(toenail)
P <- 4
L <- length(unique(toenail$ID))
Q <- 1

y <- toenail$outcome
aleph <- rep(1, N)
X <- cbind(1, unname(as.matrix(toenail[, c("treatment", "month", "treatment_month")])))
Z_tilde <- as.matrix(rep(1, N))
ll <- toenail$ID

nu_Sigma <- Q + 2
Psi_Sigma <- diag(Q)
sigma_2_beta <- 10000
mu_beta <- numeric(P)
Sigma_beta <- sigma_2_beta*diag(P)

source("binom/modules/approx.R")
source("binom/modules/accuracy.R")
source("binom/modules/time.R")
source("binom/modules/marginal.R")
