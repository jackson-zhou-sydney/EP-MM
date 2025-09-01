
# Experiments for the Salamanders dataset
# Mixed-effects binomial regression

set.seed(1)
dataset <- "salamanders"

source("setup.R")
source("binom/methods/ep_nsm.R")

sourceCpp("binom/methods/ep.cpp")
sourceCpp("binom/methods/ep_nsm.cpp")

mcmc_tilted_s <- suppressMessages(cmdstan_model("binom/methods/tilted_s.stan", stanc_options = list("O1")))
mcmc_tilted_g <- suppressMessages(cmdstan_model("binom/methods/tilted_g.stan", stanc_options = list("O1")))

library(glmmTMB)
data("Salamanders")
salamanders <- Salamanders |> 
  clean_names() |> 
  mutate(site = as.numeric(factor(site)),
         mined = ifelse(mined == "yes", 1, 0))

salamanders$mined <- scale(salamanders$mined)
salamanders$cover <- scale(salamanders$cover)
salamanders$dop <- scale(salamanders$dop)
salamanders$wtemp <- scale(salamanders$wtemp)

N <- nrow(salamanders)
P <- 3
L <- length(unique(salamanders$site))
Q <- 4

y <- as.numeric(salamanders$count > 0)
aleph <- rep(1, N)
X <- cbind(1, unname(as.matrix(salamanders[, c("mined", "cover")])))
Z_tilde <- cbind(1, as.matrix(salamanders[, "wtemp"]), as.matrix(salamanders[, "wtemp"])^2, as.matrix(salamanders[, "dop"]))
ll <- salamanders$site

nu_Sigma <- Q + 2
Psi_Sigma <- diag(Q)
sigma_2_beta <- 10000
mu_beta <- numeric(P)
Sigma_beta <- sigma_2_beta*diag(P)

source("binom/modules/approx.R")
source("binom/modules/accuracy.R")
source("binom/modules/time.R")
source("binom/modules/marginal.R")
