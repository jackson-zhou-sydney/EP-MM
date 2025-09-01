
# Experiments for the Epilepsy dataset
# Mixed-effects ZIP regression

set.seed(1)
dataset <- "epilepsy"

source("setup.R")
source("zip/methods/ep_nsm.R")

sourceCpp("zip/methods/ep.cpp")
sourceCpp("zip/methods/ep_nsm.cpp")

mcmc_tilted_s <- suppressMessages(cmdstan_model("binom/methods/tilted_s.stan", stanc_options = list("O1")))
mcmc_tilted_g <- suppressMessages(cmdstan_model("binom/methods/tilted_g.stan", stanc_options = list("O1")))

data(epilepsy)
epilepsy <- epilepsy |> mutate(expind_treat = expind*treat)

epilepsy$expind <- scale(epilepsy$expind)
epilepsy$treat <- scale(epilepsy$treat)
epilepsy$expind_treat <- scale(epilepsy$expind_treat)

N <- nrow(epilepsy)
P <- 4
L <- length(unique(epilepsy$id))
Q <- 1

y <- epilepsy$seizures
o <- log(epilepsy$timeadj)
X <- cbind(1, unname(as.matrix(epilepsy[, c("expind", "treat", "expind_treat")])))
Z_tilde <- as.matrix(rep(1, N))
ll <- epilepsy$id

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
