
# Set-up

## Packages and programs
if (.Platform$OS.type == "windows") {
  julia_path <- "C:/Users/urayle/AppData/Local/Julia-0.5.0/bin/julia.exe"

  library(cmdstanr) # Markov chain Monte Carlo
  library(INLA)     # Integrated nested Laplace approximations
} else {
  .libPaths(c(.libPaths(), "r_packages/"))
  options(rcpp.cache.dir = "rcpp_cache/")
}

library(tidyverse)      # Data manipulation
library(purrr)          # More data manipulation
library(MASS)           # Write matrices to CSV files
library(janitor)        # Clean column names
library(faraway)        # Linear model data
library(kernlab)        # Maximum mean discrepancy
library(latex2exp)      # LaTeX in plots
library(CholWishart)    # Inverse-Wishart distribution
library(mvtnorm)        # Multivariate normal distribution
library(Rcpp)           # C++ code
library(RcppArmadillo)  # Linear algebra in C++
library(RcppNumerical)  # Optimisation in C++
library(microbenchmark) # Timing
library(parallel)       # Parallel computing

## Settings
mcmc_iter <- 10000
mcmc_warmup <- 1000
mcmc_chains <- 10
max_treedepth <- 10
r_hat_tol <- 1.1
inla_threads <- "1:1"
n_eval_samples <- 1000
plot_mult <- 5
plot_n <- 1024
timing_reps <- 5
n_proc <- 8

## Functions
g_mean <- function(x) exp(mean(log(x))) # Geometric mean
