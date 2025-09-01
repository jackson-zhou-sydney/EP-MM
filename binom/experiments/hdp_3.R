
# Experiments for the HDP dataset (Q = 3)
# Mixed-effects binomial regression

set.seed(1)
dataset <- "hdp_3"

source("setup.R")
source("binom/methods/ep_nsm.R")

sourceCpp("binom/methods/ep.cpp")
sourceCpp("binom/methods/ep_nsm.cpp")

mcmc_tilted_s <- suppressMessages(cmdstan_model("binom/methods/tilted_s.stan", stanc_options = list("O1")))
mcmc_tilted_g <- suppressMessages(cmdstan_model("binom/methods/tilted_g.stan", stanc_options = list("O1")))

hdp <- read.csv("data/hdp.csv")

hdp$experience <- scale(hdp$experience)
hdp$Lawsuits <- scale(hdp$lawsuits)
hdp$School <- scale(hdp$school)

N <- nrow(hdp)
P <- 2
L <- length(unique(hdp$hid))
Q <- 3

y <- hdp$y
aleph <- hdp$aleph
X <- cbind(1, unname(as.matrix(hdp[, c("experience")])))
Z_tilde <- cbind(1, as.matrix(hdp[, c("school", "lawsuits")]))
ll <- hdp$hid

nu_Sigma <- Q + 2
Psi_Sigma <- diag(Q)
sigma_2_beta <- 10000
mu_beta <- numeric(P)
Sigma_beta <- sigma_2_beta*diag(P)

source("binom/modules/approx.R")
source("binom/modules/accuracy.R")
source("binom/modules/time.R")
source("binom/modules/marginal.R")
