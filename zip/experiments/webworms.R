
# Experiments for the Webworms dataset
# Mixed-effects ZIP regression

set.seed(1)
dataset <- "webworms"

source("setup.R")
source("zip/methods/ep_nsm.R")

sourceCpp("zip/methods/ep.cpp")
sourceCpp("zip/methods/ep_nsm.cpp")

mcmc_tilted_s <- suppressMessages(cmdstan_model("binom/methods/tilted_s.stan", stanc_options = list("O1")))
mcmc_tilted_g <- suppressMessages(cmdstan_model("binom/methods/tilted_g.stan", stanc_options = list("O1")))

library(agridat)
data("beall.webworms")
webworms <- beall.webworms |> 
  mutate(block = as.numeric(factor(block, levels = paste0("B", 1:13))),
         spray = ifelse(spray == "Y", 1, 0),
         lead = ifelse(lead == "Y", 1, 0))

webworms$spray <- scale(webworms$spray)
webworms$lead <- scale(webworms$lead)

N <- nrow(webworms)
P <- 2
L <- length(unique(webworms$block))
Q <- 2

y <- webworms$y
o <- rep(0, N)
X <- cbind(1, unname(as.matrix(webworms[, c("spray")])))
Z_tilde <- cbind(1, as.matrix(webworms[, "lead"]))
ll <- webworms$block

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
