
# Experiments for the Fly dataset
# Mixed-effects ZIP regression

set.seed(1)
dataset <- "fly"

source("setup.R")
source("zip/methods/ep_nsm.R")

sourceCpp("zip/methods/ep.cpp")
sourceCpp("zip/methods/ep_nsm.cpp")

mcmc_tilted_s <- suppressMessages(cmdstan_model("binom/methods/tilted_s.stan", stanc_options = list("O1")))
mcmc_tilted_g <- suppressMessages(cmdstan_model("binom/methods/tilted_g.stan", stanc_options = list("O1")))

library(zoo)

fly <- read.csv("data/canton_data.csv") |> 
  clean_names() |> 
  dplyr::select(animal_id, eggs, age, diet, age_at_death, cohort) |> 
  mutate(age = case_when(age == 36 ~ 37,
                         TRUE ~ as.numeric(age)),
         cohort = case_when(cohort == "0019-08-23" ~ "W",
                            cohort == "0019-11-15" ~ "X",
                            cohort == "0020-03-02" ~ "Y",
                            cohort == "0020-03-16" ~ "Z")) |> 
  group_by(animal_id)|> 
  mutate(age_at_death = case_when(is.na(age_at_death) ~ max(age),
                                  TRUE ~ as.numeric(age_at_death))) |> 
  ungroup()

fly_mod <- fly |> 
  complete(animal_id, age, fill = list(eggs = 0)) |> 
  group_by(animal_id)|> 
  mutate(diet = na.locf0(diet),
         age_at_death = na.locf0(age_at_death),
         cohort = na.locf0(cohort),
         period = case_when(age <= 25 ~ "early",
                            age <= 50 ~ "medium",
                            TRUE ~ "late"),
         period = factor(period, levels = c("early", "medium", "late"))) |> 
  ungroup() |> 
  arrange(factor(animal_id, levels = unique(fly$animal_id)), age) |> 
  rename(time = age)

fly_sum <- fly_mod |> 
  group_by(cohort, diet, animal_id, period) |> 
  summarise(sum_eggs = sum(eggs)) |> 
  mutate(animal_id = factor(animal_id, levels = unique(animal_id))) |> 
  mutate(animal_id = as.numeric(animal_id))

fly_sum_mod <- as.data.frame(cbind(model.matrix(sum_eggs ~ cohort + diet*period, data = fly_sum), 
                                   animal_id = fly_sum$animal_id,
                                   sum_eggs = fly_sum$sum_eggs))[, -1] |> clean_names()

fly_sum_mod$cohort_x <- scale(fly_sum_mod$cohort_x)
fly_sum_mod$cohort_y <- scale(fly_sum_mod$cohort_y)
fly_sum_mod$cohort_z <- scale(fly_sum_mod$cohort_z)
fly_sum_mod$diet_b <- scale(fly_sum_mod$diet_b)
fly_sum_mod$diet_c <- scale(fly_sum_mod$diet_c)
fly_sum_mod$periodmedium <- scale(fly_sum_mod$periodmedium)
fly_sum_mod$periodlate <- scale(fly_sum_mod$periodlate)
fly_sum_mod$diet_b_periodmedium <- scale(fly_sum_mod$diet_b_periodmedium)
fly_sum_mod$diet_c_periodmedium <- scale(fly_sum_mod$diet_c_periodmedium)
fly_sum_mod$diet_b_periodlate <- scale(fly_sum_mod$diet_b_periodlate)
fly_sum_mod$diet_c_periodlate <- scale(fly_sum_mod$diet_c_periodlate)

N <- nrow(fly_sum_mod)
P <- 12
L <- length(unique(fly_sum_mod$animal_id))
Q <- 1

y <- fly_sum_mod$sum_eggs
o <- rep(0, N)
X <- cbind(1, unname(as.matrix(fly_sum_mod[, c("cohort_x", "cohort_y", "cohort_z", "diet_b", "diet_c",
                                               "periodmedium", "periodlate", 
                                               "diet_b_periodmedium", "diet_c_periodmedium", "diet_b_periodlate", "diet_c_periodlate")])))
Z_tilde <- as.matrix(rep(1, N))
ll <- fly_sum_mod$animal_id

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
