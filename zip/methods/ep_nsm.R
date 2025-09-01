
# Expectation propagation for mixed-effects ZIP regression (non-sparse, MCMC)

sym <- function(A) {
  return(0.5*(A + t(A)))
}

vech <- function(mat) {
  if (!is.matrix(mat) || nrow(mat) != ncol(mat)) {
    stop("Input must be a square matrix.")
  }
  mat[lower.tri(mat, diag = TRUE)]
}

vech_upper <- function(A) {
  n <- ncol(A)
  x <- numeric(n * (n + 1) / 2)
  idx <- 1
  
  for (i in 1:n) {
    x[idx:(idx + i - 1)] <- A[1:i, i]
    idx <- idx + i
  }
  
  return(x)
}

vech_inv <- function(vec) {
  len <- length(vec)
  n <- (-1 + sqrt(1 + 8 * len)) / 2
  if (n != floor(n)) {
    stop("Length of vector is not compatible with a symmetric matrix.")
  }
  n <- as.integer(n)
  
  mat <- matrix(0, n, n)
  mat[lower.tri(mat, diag = TRUE)] <- vec
  return(mat)
}

softplus <- function(x) {
  ifelse(x > 20, x, log1p(exp(-abs(x))) + pmax(x, 0))
}

softplus_inv <- function(y) {
  ifelse(y > 20, y, log(expm1(y)))
}

h_mom_s <- function(Q, mu, Sigma, eta, mcmc_tilted_s, n_samples) {
  stan_res <- mcmc_tilted_s$sample(data = list(Q = Q, mu = mu, Sigma = Sigma, eta = eta), 
                                   seed = 1, 
                                   chains = 2, 
                                   parallel_chains = 2,
                                   iter_sampling = n_samples,
                                   iter_warmup = round(n_samples/10),
                                   max_treedepth = 10,
                                   init = 0,
                                   refresh = 0,
                                   show_messages = F,
                                   show_exceptions = F,
                                   diagnostics = "")
  
  mcmc_samples_all <- as.matrix(stan_res$draws(format = "df"))
  mcmc_samples_alpha <- unname(mcmc_samples_all[, grep("alpha", colnames(mcmc_samples_all))])
  
  return(list(mu_h = colMeans(mcmc_samples_alpha), Sigma_h = cov(mcmc_samples_alpha)))
}

h_mom_g <- function(Q, nu, Psi, mu, Sigma, eta, mcmc_tilted_g, n_samples) {
  stan_res <- mcmc_tilted_g$sample(data = list(Q = Q, nu = nu, Psi = Psi, mu = mu, Sigma = Sigma, eta = eta), 
                                   seed = 1, 
                                   chains = 2, 
                                   parallel_chains = 2,
                                   iter_sampling = n_samples,
                                   iter_warmup = round(n_samples/10),
                                   max_treedepth = 10,
                                   init = 0,
                                   refresh = 0,
                                   show_messages = F,
                                   show_exceptions = F,
                                   diagnostics = "")
  
  mcmc_samples_all <- as.matrix(stan_res$draws(format = "df"))
  mcmc_samples_xi <- unname(mcmc_samples_all[, grep("xi", colnames(mcmc_samples_all)), drop = F])
  
  return(list(mu_h = colMeans(mcmc_samples_xi), Sigma_h = cov(mcmc_samples_xi)))
}

ep_nsm <- function(N, P, L, Q, y, o, X, Z_tilde, ll,
                   nu_Sigma, Psi_Sigma, mu_tau, Sigma_tau, mu_beta, Sigma_beta,
                   r_f_star, Q_f_star, r_s_star, Q_s_star, r_g_star, Q_g_star,
                   mcmc_tilted_s, mcmc_tilted_g,
                   eta, zeta, min_passes, max_passes,
                   thresh, n_grid, mult, n_samples, verbose) {
  # Expectation propagation for mixed-effects ZIP regression (non-sparse, MCMC)
  bmd_Q_f_star <- 0
  bmd_r_f_star <- 0
  bmd_Q_s_star <- 0
  bmd_r_s_star <- 0
  bmd_Q_g_star <- 0
  bmd_r_g_star <- 0
  
  # Parameter initialisation
  Q_f_star_vals <- array(0, c(2, 2, N))
  r_f_star_vals <- matrix(0, 2, N)
  
  Q_s_star_vals <- array(0, c(Q + 0.5*Q*(Q + 1), Q + 0.5*Q*(Q + 1), L))
  r_s_star_vals <- matrix(0, Q + 0.5*Q*(Q + 1), L)
  
  Q_g_star_val <- matrix(0, 0.5*Q*(Q + 1), 0.5*Q*(Q + 1))
  r_g_star_val <- numeric(0.5*Q*(Q + 1))
  
  Q_dot <- matrix(0, L*Q + 0.5*Q*(Q + 1) + P + 1, L*Q + 0.5*Q*(Q + 1) + P + 1)
  r_dot <- numeric(L*Q + 0.5*Q*(Q + 1) + P + 1)
  
  Q_beta <- sym(solve(Sigma_beta))
  r_beta <- Q_beta%*%mu_beta
  
  Q_dot[(L*Q + 0.5*Q*(Q + 1) + 1):(L*Q + 0.5*Q*(Q + 1) + P), (L*Q + 0.5*Q*(Q + 1) + 1):(L*Q + 0.5*Q*(Q + 1) + P)] <- Q_beta
  r_dot[(L*Q + 0.5*Q*(Q + 1) + 1):(L*Q + 0.5*Q*(Q + 1) + P)] <- r_beta
  
  Q_tau <- 1/Sigma_tau
  r_tau <- Q_tau*mu_tau
  
  Q_dot[L*Q + 0.5*Q*(Q + 1) + P + 1, L*Q + 0.5*Q*(Q + 1) + P + 1] <- Q_tau
  r_dot[L*Q + 0.5*Q*(Q + 1) + P + 1] <- r_tau
  
  # Likelihood sites
  for (n in 1:N) {
    l <- ll[n]
    
    Q_f_star_vals[, , n] <- Q_f_star
    r_f_star_vals[, n] <- r_f_star
    
    A <- matrix(0, L*Q + 0.5*Q*(Q + 1) + P + 1, 2)
    A[((l - 1)*Q + 1):(l*Q), 1] <- Z_tilde[n, ]
    A[(L*Q + 0.5*Q*(Q + 1) + 1):(L*Q + 0.5*Q*(Q + 1) + P), 1] <- X[n, ]
    A[L*Q + 0.5*Q*(Q + 1) + P + 1, 2] <- 1
    
    AQAT <- A%*%Q_f_star%*%t(A)
    Ar <- A%*%r_f_star
    
    Q_dot <- Q_dot + AQAT
    r_dot <- r_dot + Ar
  }
  
  # Random-effects sites
  for (l in 1:L) {
    Q_s_star_vals[, , l] <- Q_s_star
    r_s_star_vals[, l] <- r_s_star
    
    A <- matrix(0, L*Q + 0.5*Q*(Q + 1) + P + 1, Q + 0.5*Q*(Q + 1))
    A[((l - 1)*Q + 1):(l*Q), 1:Q] <- diag(Q)
    A[(L*Q + 1):(L*Q + 0.5*Q*(Q + 1)), (Q + 1):(Q + 0.5*Q*(Q + 1))] <- diag(0.5*Q*(Q + 1))
    
    AQAT <- A%*%Q_s_star%*%t(A)
    Ar <- A%*%r_s_star
    
    Q_dot <- Q_dot + AQAT
    r_dot <- r_dot + Ar
  }
  
  # Prior site
  Q_g_star_val <- Q_g_star
  r_g_star_val <- r_g_star
  
  A <- matrix(0, L*Q + 0.5*Q*(Q + 1) + P + 1, 0.5*Q*(Q + 1))
  A[(L*Q + 1):(L*Q + 0.5*Q*(Q + 1)), ] <- diag(0.5*Q*(Q + 1))
  
  AQAT <- A%*%Q_g_star%*%t(A)
  Ar <- A%*%r_g_star
  
  Q_dot <- Q_dot + AQAT
  r_dot <- r_dot + Ar
  
  Sigma_dot <- sym(solve(Q_dot))
  mu_dot <- Sigma_dot%*%r_dot
  
  # Main EP loop
  for (pass in 1:max_passes) {
    # Delta initialisation
    deltas_Q_f_star <- numeric(N)
    deltas_r_f_star <- numeric(N)
    deltas_Q_s_star <- numeric(L)
    deltas_r_s_star <- numeric(L)
    delta_Q_g_star <- 0
    delta_r_g_star <- 0
    
    Q_dot_new <- matrix(0, L*Q + 0.5*Q*(Q + 1) + P + 1, L*Q + 0.5*Q*(Q + 1) + P + 1)
    r_dot_new <- numeric(L*Q + 0.5*Q*(Q + 1) + P + 1)
    
    Q_dot_new[(L*Q + 0.5*Q*(Q + 1) + 1):(L*Q + 0.5*Q*(Q + 1) + P), (L*Q + 0.5*Q*(Q + 1) + 1):(L*Q + 0.5*Q*(Q + 1) + P)] <- Q_beta
    r_dot_new[(L*Q + 0.5*Q*(Q + 1) + 1):(L*Q + 0.5*Q*(Q + 1) + P)] <- r_beta
    
    Q_dot_new[L*Q + 0.5*Q*(Q + 1) + P + 1, L*Q + 0.5*Q*(Q + 1) + P + 1] <- Q_tau
    r_dot_new[L*Q + 0.5*Q*(Q + 1) + P + 1] <- r_tau
    
    if (verbose) {
      print(paste0("---- Current pass: ", pass, " ----"))
    }
    
    for (k in 1:(N + L + 1)) {
      if (k <= N) {
        # Likelihood sites
        n <- k
        l <- ll[n]
        
        A <- matrix(0, L*Q + 0.5*Q*(Q + 1) + P + 1, 2)
        A[((l - 1)*Q + 1):(l*Q), 1] <- Z_tilde[n, ]
        A[(L*Q + 0.5*Q*(Q + 1) + 1):(L*Q + 0.5*Q*(Q + 1) + P), 1] <- X[n, ]
        A[L*Q + 0.5*Q*(Q + 1) + P + 1, 2] <- 1
        
        Sigma_dot_star <- t(A)%*%Sigma_dot%*%A
        mu_dot_star <- t(A)%*%mu_dot
        
        Q_dot_star <- sym(solve(Sigma_dot_star))
        r_dot_star <- Q_dot_star%*%mu_dot_star
        
        Q_cav_star <- Q_dot_star - eta*Q_f_star_vals[, , n]
        r_cav_star <- r_dot_star - eta*r_f_star_vals[, n]
        
        if (min(eigen(Q_cav_star)$values) <= 0) {
          AQAT <- A%*%Q_f_star_vals[, , n]%*%t(A)
          Ar <- A%*%r_f_star_vals[, n]
          
          Q_dot_new <- Q_dot_new + AQAT
          r_dot_new <- r_dot_new + Ar
          
          next
        }
        
        Sigma_cav_star <- sym(solve(Q_cav_star))
        mu_cav_star <- Sigma_cav_star%*%r_cav_star
        
        h_mom_f_res <- h_mom_f(y[n], o[n], mu_cav_star, Sigma_cav_star, eta, n_grid, mult)
        Sigma_h_star <- h_mom_f_res$Sigma_h
        mu_h_star <- h_mom_f_res$mu_h
        
        Q_h_star <- sym(solve(Sigma_h_star))
        r_h_star <- Q_h_star%*%mu_h_star
        
        Q_new_star <- (1 - zeta)*Q_f_star_vals[, , n] + (zeta/eta)*(Q_h_star - Q_cav_star)
        r_new_star <- (1 - zeta)*r_f_star_vals[, n] + (zeta/eta)*(r_h_star - r_cav_star)
        
        Q_dif_star <- Q_new_star - Q_f_star_vals[, , n]
        r_dif_star <- r_new_star - r_f_star_vals[, n]
        
        deltas_Q_f_star[n] <- norm(Q_dif_star, "F")
        deltas_r_f_star[n] <- norm(r_dif_star, "2")
        
        Q_f_star_vals[, , n] <- Q_new_star
        r_f_star_vals[, n] <- r_new_star
        
        AQAT <- A%*%Q_new_star%*%t(A)
        Ar <- A%*%r_new_star
        
        Q_dot_new <- Q_dot_new + AQAT
        r_dot_new <- r_dot_new + Ar
      } else if (k <= N + L) {
        # Random-effects sites
        l <- k - N
        
        A <- matrix(0, L*Q + 0.5*Q*(Q + 1) + P + 1, Q + 0.5*Q*(Q + 1))
        A[((l - 1)*Q + 1):(l*Q), 1:Q] <- diag(Q)
        A[(L*Q + 1):(L*Q + 0.5*Q*(Q + 1)), (Q + 1):(Q + 0.5*Q*(Q + 1))] <- diag(0.5*Q*(Q + 1))
        
        Sigma_dot_star <- t(A)%*%Sigma_dot%*%A
        mu_dot_star <- t(A)%*%mu_dot
        
        Q_dot_star <- sym(solve(Sigma_dot_star))
        r_dot_star <- Q_dot_star%*%mu_dot_star
        
        Q_cav_star <- Q_dot_star - eta*Q_s_star_vals[, , l]
        r_cav_star <- r_dot_star - eta*r_s_star_vals[, l]
        
        if (min(eigen(Q_cav_star)$values) <= 0) {
          AQAT <- A%*%Q_s_star_vals[, , l]%*%t(A)
          Ar <- A%*%r_s_star_vals[, l]
          
          Q_dot_new <- Q_dot_new + AQAT
          r_dot_new <- r_dot_new + Ar
          
          next
        }
        
        Sigma_cav_star <- sym(solve(Q_cav_star))
        mu_cav_star <- Sigma_cav_star%*%r_cav_star
        
        h_mom_s_res <- h_mom_s(Q, as.vector(mu_cav_star), Sigma_cav_star, eta, mcmc_tilted_s, n_samples)
        Sigma_h_star <- h_mom_s_res$Sigma_h
        mu_h_star <- h_mom_s_res$mu_h
        
        Q_h_star <- ((n_samples - (Q + 0.5*Q*(Q + 1)) - 2)/(n_samples - 1))*sym(solve(Sigma_h_star)) # Adjustment for bias
        r_h_star <- Q_h_star%*%mu_h_star
        
        Q_new_star <- (1 - zeta)*Q_s_star_vals[, , l] + (zeta/eta)*(Q_h_star - Q_cav_star)
        r_new_star <- (1 - zeta)*r_s_star_vals[, l] + (zeta/eta)*(r_h_star - r_cav_star)
        
        Q_dif_star <- Q_new_star - Q_s_star_vals[, , l]
        r_dif_star <- r_new_star - r_s_star_vals[, l]
        
        deltas_Q_s_star[l] <- norm(Q_dif_star, "F")
        deltas_r_s_star[l] <- norm(r_dif_star, "2")
        
        Q_s_star_vals[, , l] <- Q_new_star
        r_s_star_vals[, l] <- r_new_star
        
        AQAT <- A%*%Q_new_star%*%t(A)
        Ar <- A%*%r_new_star
        
        Q_dot_new <- Q_dot_new + AQAT
        r_dot_new <- r_dot_new + Ar
      } else {
        # Prior site
        A <- matrix(0, L*Q + 0.5*Q*(Q + 1) + P + 1, 0.5*Q*(Q + 1))
        A[(L*Q + 1):(L*Q + 0.5*Q*(Q + 1)), ] <- diag(0.5*Q*(Q + 1))
        
        Sigma_dot_star <- t(A)%*%Sigma_dot%*%A
        mu_dot_star <- t(A)%*%mu_dot
        
        Q_dot_star <- sym(solve(Sigma_dot_star))
        r_dot_star <- Q_dot_star%*%mu_dot_star
        
        Q_cav_star <- Q_dot_star - eta*Q_g_star_val
        r_cav_star <- r_dot_star - eta*r_g_star_val
        
        if (min(eigen(Q_cav_star)$values) <= 0) {
          AQAT <- A%*%Q_g_star_val%*%t(A)
          Ar <- A%*%r_g_star_val
          
          Q_dot_new <- Q_dot_new + AQAT
          r_dot_new <- r_dot_new + Ar
          
          next
        }
        
        Sigma_cav_star <- sym(solve(Q_cav_star))
        mu_cav_star <- Sigma_cav_star%*%r_cav_star
        
        h_mom_g_res <- h_mom_g(Q, nu_Sigma, Psi_Sigma, as.vector(mu_cav_star), Sigma_cav_star, eta, mcmc_tilted_g, n_samples)
        Sigma_h_star <- h_mom_g_res$Sigma_h
        mu_h_star <- h_mom_g_res$mu_h
        
        Q_h_star <- ((n_samples - 0.5*Q*(Q + 1) - 2)/(n_samples - 1))*sym(solve(Sigma_h_star)) # Adjustment for bias
        r_h_star <- Q_h_star%*%mu_h_star
        
        Q_new_star <- (1 - zeta)*Q_g_star_val + (zeta/eta)*(Q_h_star - Q_cav_star)
        r_new_star <- (1 - zeta)*r_g_star_val + (zeta/eta)*(r_h_star - r_cav_star)
        
        Q_dif_star <- Q_new_star - Q_g_star_val
        r_dif_star <- r_new_star - r_g_star_val
        
        delta_Q_g_star <- norm(Q_dif_star, "F")
        delta_r_g_star <- norm(r_dif_star, "2")
        
        Q_g_star_val <- Q_new_star
        r_g_star_val <- r_new_star
        
        AQAT <- A%*%Q_new_star%*%t(A)
        Ar <- A%*%r_new_star
        
        Q_dot_new <- Q_dot_new + AQAT
        r_dot_new <- r_dot_new + Ar
      }
    }
    
    Q_dot <- Q_dot_new
    r_dot <- r_dot_new
    
    Sigma_dot <- sym(solve(Q_dot))
    mu_dot <- Sigma_dot%*%r_dot
    
    if (pass <= 4) {
      md_Q_f_star <- max(deltas_Q_f_star)
      md_r_f_star <- max(deltas_r_f_star)
      md_Q_s_star <- max(deltas_Q_s_star)
      md_r_s_star <- max(deltas_r_s_star)
      
      if (verbose) {
        print(paste0("Maximum delta for Q_f_star: ", round(md_Q_f_star, 3)))
        print(paste0("Maximum delta for r_f_star: ", round(md_r_f_star, 3)))
        print(paste0("Maximum delta for Q_s_star: ", round(md_Q_s_star, 3)))
        print(paste0("Maximum delta for r_s_star: ", round(md_r_s_star, 3)))
        print(paste0("Maximum delta for Q_g_star: ", round(delta_Q_g_star, 3)))
        print(paste0("Maximum delta for r_g_star: ", round(delta_r_g_star, 3)))
      }
      
      # Baseline maximum deltas
      bmd_Q_f_star <- bmd_Q_f_star + 0.25*md_Q_f_star
      bmd_r_f_star <- bmd_r_f_star + 0.25*md_r_f_star
      bmd_Q_s_star <- bmd_Q_s_star + 0.25*md_Q_s_star
      bmd_r_s_star <- bmd_r_s_star + 0.25*md_r_s_star
      bmd_Q_g_star <- bmd_Q_g_star + 0.25*delta_Q_g_star
      bmd_r_g_star <- bmd_r_g_star + 0.25*delta_r_g_star
      
      next
    }
    
    md_Q_f_star <- max(deltas_Q_f_star)
    md_r_f_star <- max(deltas_r_f_star)
    md_Q_s_star <- max(deltas_Q_s_star)
    md_r_s_star <- max(deltas_r_s_star)
    
    if (verbose) {
      print(paste0("Maximum delta for Q_f_star: ", round(md_Q_f_star, 3)))
      print(paste0("Maximum delta for r_f_star: ", round(md_r_f_star, 3)))
      print(paste0("Maximum delta for Q_s_star: ", round(md_Q_s_star, 3)))
      print(paste0("Maximum delta for r_s_star: ", round(md_r_s_star, 3)))
      print(paste0("Maximum delta for Q_g_star: ", round(delta_Q_g_star, 3)))
      print(paste0("Maximum delta for r_g_star: ", round(delta_r_g_star, 3)))
    }
    
    if (thresh*bmd_Q_f_star > md_Q_f_star && thresh*bmd_r_f_star > md_r_f_star) {
      if (verbose) {
        print("EP has converged; stopping EP")
      }
      
      break
    }
  }
  
  # Return mean parameters
  return(list(mu_dot = mu_dot, Sigma_dot = Sigma_dot))
}

ep_nsm_get_marginals <- function(N, P, L, Q, mu_dot, Sigma_dot) {
  # Expectation propagation for mixed-effects ZIP regression (non-sparse, MCMC)
  # Compute one-dimensional marginals from EP approximation
  return(list(mu = mu_dot, Sigma = diag(Sigma_dot)))
}

ep_nsm_get_samples <- function(N, P, L, Q, mu_dot, Sigma_dot, M) {
  # Expectation propagation for mixed-effects ZIP regression (non-sparse, MCMC)
  # Generate samples from EP approximation
  
  # Samples for theta
  theta_samples <- rmvnorm(M, mu_dot, Sigma_dot)
  
  # Samples for lambda
  lambda_samples <- theta_samples[, -((L*Q + 1):(L*Q + 0.5*Q*(Q + 1)))]
  
  # Samples for Sigma
  xi_samples <- theta_samples[, (L*Q + 1):(L*Q + 0.5*Q*(Q + 1)), drop = F]
  Sigma_samples <- matrix(0, M, 0.5*Q*(Q + 1))
  
  for (m in 1:M) {
    xi_sample <- xi_samples[m, ]
    L_xi_sample <- vech_inv(xi_sample)
    diag(L_xi_sample) <- softplus(diag(L_xi_sample))
    Sigma_xi_sample <- L_xi_sample%*%t(L_xi_sample)
    
    Sigma_samples[m, ] <- vech_upper(Sigma_xi_sample)
  }
  
  return(cbind(lambda_samples, Sigma_samples))
}
