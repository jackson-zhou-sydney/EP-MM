
# Experiments for the CTSIB dataset
# Mixed-effects binomial regression

set.seed(1)
dataset <- "ctsib"

source("setup.R")
source("binom/methods/ep_nsm.R")

sourceCpp("binom/methods/ep.cpp")
sourceCpp("binom/methods/ep_nsm.cpp")

mcmc_tilted_s <- suppressMessages(cmdstan_model("binom/methods/tilted_s.stan", stanc_options = list("O1")))
mcmc_tilted_g <- suppressMessages(cmdstan_model("binom/methods/tilted_g.stan", stanc_options = list("O1")))

data(ctsib)
ctsib$male <- ifelse(ctsib$Sex == "male", 1, 0)
ctsib$norm <- ifelse(ctsib$Surface == "norm", 1, 0)
ctsib$dome <- ifelse(ctsib$Vision == "dome", 1, 0)
ctsib$open <- ifelse(ctsib$Vision == "open", 1, 0)
ctsib$stable <- ifelse(ctsib$CTSIB == 1, 1, 0)

ctsib$male <- scale(ctsib$male)
ctsib$Age <- scale(ctsib$Age)
ctsib$Height <- scale(ctsib$Height)
ctsib$Weight <- scale(ctsib$Weight)
ctsib$norm <- scale(ctsib$norm)
ctsib$dome <- scale(ctsib$dome)
ctsib$open <- scale(ctsib$open)

N <- nrow(ctsib)
P <- 8
L <- length(unique(ctsib$Subject))
Q <- 1

y <- ctsib$stable
aleph <- rep(1, N)
X <- cbind(1, unname(as.matrix(ctsib[, c("male", "Age", "Height", "Weight", "norm", "dome", "open")])))
Z_tilde <- as.matrix(rep(1, N))
ll <- ctsib$Subject

nu_Sigma <- Q + 2
Psi_Sigma <- diag(Q)
sigma_2_beta <- 10000
mu_beta <- numeric(P)
Sigma_beta <- sigma_2_beta*diag(P)

source("binom/modules/approx.R")
source("binom/modules/accuracy.R")
source("binom/modules/time.R")
source("binom/modules/marginal.R")
