
# Distributed expectation propagation for mixed-effects binomial regression

dep <- function(N, P, L, Q, y, aleph, X, Z_tilde, ll,
                nu_Sigma, Psi_Sigma, mu_beta, Sigma_beta,
                r_f_star, Q_f_star, r_s_1, Q_s_1, nu_s_2, Psi_s_2,
                eta, zeta, min_passes, max_passes,
                thresh_1, thresh_2, n_grid, mult, cl, verbose) {
  # Distributed expectation propagation for mixed-effects binomial regression
  # Central process code
  bmd_Q_f_star <- 0
  bmd_r_f_star <- 0
  bmd_Q_s_1 <- 0
  bmd_r_s_1 <- 0
  bmd_Psi_dot <- 0
  bmd_nu_dot <- 0
  
  beta_natural_res <- beta_natural(mu_beta, Sigma_beta)
  Q_beta <- beta_natural_res$Q_beta
  r_beta <- beta_natural_res$r_beta
  
  # Cluster initialisation
  if (verbose) print("---- Initialising clusters ----")
  L_split <- clusterSplit(cl, 1:L)
  
  for (i in 1:length(cl)) {
    L_split_vals <- L_split[[i]]
    N_split_vals <- which(ll %in% L_split_vals)
    
    N_proc <- length(N_split_vals)
    L_proc <- length(L_split_vals)
    
    y_proc <- y[N_split_vals]
    aleph_proc <- aleph[N_split_vals]
    X_proc <- X[N_split_vals, , drop = F]
    Z_tilde_proc <- Z_tilde[N_split_vals, , drop = F]
    ll_proc <- ll[N_split_vals]
    
    clusterExport(cl[i], c("N_proc", "P", "L", "L_proc", "L_split_vals", "Q", "y_proc", "aleph_proc", "X_proc", "Z_tilde_proc", "ll_proc",
                           "r_f_star", "Q_f_star", "r_s_1", "Q_s_1", 
                           "eta", "zeta", "n_grid", "mult"), 
                  envir = environment())
  }
  
  # Parameter initialisation
  if (verbose) print("---- Initialising parameters ----")
  
  cluster_eval_res <- clusterEvalQ(cl, {init_theta_res <- init_theta(N_proc, P, L, L_proc, L_split_vals - 1, Q, X_proc, Z_tilde_proc, ll_proc - 1,
                                                                     r_f_star, Q_f_star, r_s_1, Q_s_1)
  
                                        Q_f_star_vals_proc <- init_theta_res$Q_f_star_vals_proc
                                        r_f_star_vals_proc <- init_theta_res$r_f_star_vals_proc
                                        Q_s_1_vals_proc <- init_theta_res$Q_s_1_vals_proc
                                        r_s_1_vals_proc <- init_theta_res$r_s_1_vals_proc
  
                                        list(B_11_proc = init_theta_res$B_11_proc,
                                             B_12_proc = init_theta_res$B_12_proc,
                                             B_22_proc = init_theta_res$B_22_proc,
                                             d_1_proc = init_theta_res$d_1_proc,
                                             d_2_proc = init_theta_res$d_2_proc,
                                             B_12_til_proc = init_theta_res$B_12_til_proc,
                                             d_1_til_proc = init_theta_res$d_1_til_proc,
                                             B_12_bar_proc = init_theta_res$B_12_bar_proc)})
  
  cluster_eval_res_t <- list_transpose(cluster_eval_res, simplify = F)
  
  B_11 <- Reduce("+", cluster_eval_res_t[["B_11_proc"]])
  B_12 <- Reduce("+", cluster_eval_res_t[["B_12_proc"]])
  B_22 <- Reduce("+", cluster_eval_res_t[["B_22_proc"]]) + Q_beta
  d_1 <- Reduce("+", cluster_eval_res_t[["d_1_proc"]])
  d_2 <- Reduce("+", cluster_eval_res_t[["d_2_proc"]]) + r_beta
  
  B_12_til <- Reduce("+", cluster_eval_res_t[["B_12_til_proc"]])
  d_1_til <- Reduce("+", cluster_eval_res_t[["d_1_til_proc"]])
  B_12_bar <- Reduce("+", cluster_eval_res_t[["B_12_bar_proc"]])
  
  aux_stat_res <- aux_stat(B_22, B_12_bar)
  S <- aux_stat_res$S
  S_inv <- aux_stat_res$S_inv
  
  init_Sigma_res <- init_Sigma(L, Q, nu_Sigma, Psi_Sigma, nu_s_2, Psi_s_2)
  Psi_dot <- init_Sigma_res$Psi_dot
  nu_dot <- init_Sigma_res$nu_dot
  
  cavity_res <- cavity(L, Q, nu_Sigma, Psi_Sigma, nu_dot, Psi_dot)
  Psi_cav <- cavity_res$Psi_cav
  nu_cav <- cavity_res$nu_cav
  
  # Main EP loop
  for (pass in 1:max_passes) {
    if (verbose) print(paste0("---- Current pass: ", pass, " ----"))
    
    # Refine theta component of site approximations
    clusterExport(cl, c("B_11", "d_1", "d_2", "B_12_til", "d_1_til", "S_inv", "Psi_cav", "nu_cav"), envir = environment())
    
    cluster_eval_res <- clusterEvalQ(cl, {refine_theta_res <- refine_theta(N_proc, P, L, L_proc, L_split_vals - 1, Q, y_proc, aleph_proc, X_proc, Z_tilde_proc, ll_proc - 1,
                                                                           r_f_star_vals_proc, Q_f_star_vals_proc, r_s_1_vals_proc, Q_s_1_vals_proc,
                                                                           B_11, d_1, d_2, B_12_til, d_1_til, S_inv, nu_cav, Psi_cav,
                                                                           eta, zeta, n_grid, mult)
    
                                          Q_f_star_vals_proc <- refine_theta_res$Q_f_star_vals_proc
                                          r_f_star_vals_proc <- refine_theta_res$r_f_star_vals_proc
                                          Q_s_1_vals_proc <- refine_theta_res$Q_s_1_vals_proc
                                          r_s_1_vals_proc <- refine_theta_res$r_s_1_vals_proc
                                          
                                          list(B_11_proc = refine_theta_res$B_11_proc,
                                               B_12_proc = refine_theta_res$B_12_proc,
                                               B_22_proc = refine_theta_res$B_22_proc,
                                               d_1_proc = refine_theta_res$d_1_proc,
                                               d_2_proc = refine_theta_res$d_2_proc,
                                               B_12_til_proc = refine_theta_res$B_12_til_proc,
                                               d_1_til_proc = refine_theta_res$d_1_til_proc,
                                               B_12_bar_proc = refine_theta_res$B_12_bar_proc,
                                               md_Q_f_star_proc = refine_theta_res$md_Q_f_star_proc,
                                               md_r_f_star_proc = refine_theta_res$md_r_f_star_proc,
                                               md_Q_s_1_proc = refine_theta_res$md_Q_s_1_proc,
                                               md_r_s_1_proc = refine_theta_res$md_r_s_1_proc)})
    
    cluster_eval_res_t <- list_transpose(cluster_eval_res, simplify = F)
    
    B_11 <- Reduce("+", cluster_eval_res_t[["B_11_proc"]])
    B_12 <- Reduce("+", cluster_eval_res_t[["B_12_proc"]])
    B_22 <- Reduce("+", cluster_eval_res_t[["B_22_proc"]]) + Q_beta
    d_1 <- Reduce("+", cluster_eval_res_t[["d_1_proc"]])
    d_2 <- Reduce("+", cluster_eval_res_t[["d_2_proc"]]) + r_beta
    
    B_12_til <- Reduce("+", cluster_eval_res_t[["B_12_til_proc"]])
    d_1_til <- Reduce("+", cluster_eval_res_t[["d_1_til_proc"]])
    B_12_bar <- Reduce("+", cluster_eval_res_t[["B_12_bar_proc"]])
    
    aux_stat_res <- aux_stat(B_22, B_12_bar)
    S <- aux_stat_res$S
    S_inv <- aux_stat_res$S_inv
    
    # Moment propagation step
    refine_Sigma_res <- refine_Sigma(P, L, Q, nu_Sigma, Psi_Sigma, B_11, d_1, d_2, B_12_til, d_1_til, S_inv, nu_dot, Psi_dot)
    Psi_dot <- refine_Sigma_res$Psi_dot_new
    nu_dot <- refine_Sigma_res$nu_dot_new
    
    cavity_res <- cavity(L, Q, nu_Sigma, Psi_Sigma, nu_dot, Psi_dot)
    Psi_cav <- cavity_res$Psi_cav
    nu_cav <- cavity_res$nu_cav
    
    if (pass <= 4) {
      md_Q_f_star <- max(as.numeric(cluster_eval_res_t[["md_Q_f_star_proc"]]))
      md_r_f_star <- max(as.numeric(cluster_eval_res_t[["md_r_f_star_proc"]]))
      md_Q_s_1 <- max(as.numeric(cluster_eval_res_t[["md_Q_s_1_proc"]]))
      md_r_s_1 <- max(as.numeric(cluster_eval_res_t[["md_r_s_1_proc"]]))
      md_Psi_dot <- refine_Sigma_res$md_Psi_dot
      md_nu_dot <- refine_Sigma_res$md_nu_dot
      
      if (verbose) {
        print(paste0("Maximum delta for Q_f_star: ", round(md_Q_f_star, 3)))
        print(paste0("Maximum delta for r_f_star: ", round(md_r_f_star, 3)))
        print(paste0("Maximum delta for Q_s_1: ", round(md_Q_s_1, 3)))
        print(paste0("Maximum delta for r_s_1: ", round(md_r_s_1, 3)))
        print(paste0("Maximum delta for Psi_dot: ", round(md_Psi_dot, 3)))
        print(paste0("Maximum delta for nu_dot: ", round(md_nu_dot, 3)))
      }
      
      # Baseline maximum deltas
      bmd_Q_f_star <- bmd_Q_f_star + 0.25*md_Q_f_star
      bmd_r_f_star <- bmd_r_f_star + 0.25*md_r_f_star
      bmd_Q_s_1 <- bmd_Q_s_1 + 0.25*md_Q_s_1
      bmd_r_s_1 <- bmd_r_s_1 + 0.25*md_r_s_1
      bmd_Psi_dot <- bmd_Psi_dot + 0.25*md_Psi_dot
      bmd_nu_dot <- bmd_nu_dot + 0.25*md_nu_dot
      
      next
    }
    
    md_Q_f_star <- max(as.numeric(cluster_eval_res_t[["md_Q_f_star_proc"]]))
    md_r_f_star <- max(as.numeric(cluster_eval_res_t[["md_r_f_star_proc"]]))
    md_Q_s_1 <- max(as.numeric(cluster_eval_res_t[["md_Q_s_1_proc"]]))
    md_r_s_1 <- max(as.numeric(cluster_eval_res_t[["md_r_s_1_proc"]]))
    md_Psi_dot <- refine_Sigma_res$md_Psi_dot
    md_nu_dot <- refine_Sigma_res$md_nu_dot
    
    if (verbose) {
      print(paste0("Maximum delta for Q_f_star: ", round(md_Q_f_star, 3)))
      print(paste0("Maximum delta for r_f_star: ", round(md_r_f_star, 3)))
      print(paste0("Maximum delta for Q_s_1: ", round(md_Q_s_1, 3)))
      print(paste0("Maximum delta for r_s_1: ", round(md_r_s_1, 3)))
      print(paste0("Maximum delta for Psi_dot: ", round(md_Psi_dot, 3)))
      print(paste0("Maximum delta for nu_dot: ", round(md_nu_dot, 3)))
    }
    
    if (thresh_1*bmd_Q_f_star > md_Q_f_star && thresh_1*bmd_r_f_star > md_r_f_star && thresh_1*bmd_Q_s_1 > md_Q_s_1 && thresh_1*bmd_r_s_1 > md_r_s_1 && thresh_2*bmd_Psi_dot > md_Psi_dot && thresh_2*bmd_nu_dot > md_nu_dot && pass >= min_passes) {
      if (verbose) print("EP has converged; stopping EP")
      break
    }
  }
  
  # Return natural parameters
  return(list(B_11 = B_11, d_1 = d_1, d_2 = d_2, nu_dot = nu_dot, Psi_dot = Psi_dot,
              B_12_til = B_12_til, d_1_til = d_1_til, S = S, S_inv = S_inv))
}
