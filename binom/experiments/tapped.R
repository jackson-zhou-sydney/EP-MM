
# Experiments for the Tapped dataset
# Mixed-effects binomial regression

set.seed(1)
dataset <- "tapped"

source("setup.R")
source("binom/methods/ep_nsm.R")

sourceCpp("binom/methods/ep.cpp")
sourceCpp("binom/methods/ep_nsm.cpp")

mcmc_tilted_s <- suppressMessages(cmdstan_model("binom/methods/tilted_s.stan", stanc_options = list("O1")))
mcmc_tilted_g <- suppressMessages(cmdstan_model("binom/methods/tilted_g.stan", stanc_options = list("O1")))

tapped <- read.csv(url("https://osf.io/pwdzx/download")) |>
  na.omit() |>
  mutate(tapped = ifelse(tapped == "Tapped", 1, 0),
         fast = ifelse(speechrate == "fast", 1, 0),
         trans = ifelse(syntax == "transitive", 1, 0),
         participant = as.numeric(as.factor(participant)))

tapped$fast <- scale(tapped$fast)
tapped$vowelduration <- scale(tapped$vowelduration)
tapped$trans <- scale(tapped$trans)

N <- nrow(tapped)
P <- 3
L <- length(unique(tapped$participant))
Q <- 2

y <- tapped$tapped
aleph <- rep(1, N)
X <- cbind(1, unname(as.matrix(tapped[, c("fast", "trans")])))
Z_tilde <- cbind(1, as.matrix(tapped[, "vowelduration"]))
ll <- tapped$participant

nu_Sigma <- Q + 2
Psi_Sigma <- diag(Q)
sigma_2_beta <- 10000
mu_beta <- numeric(P)
Sigma_beta <- sigma_2_beta*diag(P)

source("binom/modules/approx.R")
source("binom/modules/accuracy.R")
source("binom/modules/time.R")
source("binom/modules/marginal.R")
