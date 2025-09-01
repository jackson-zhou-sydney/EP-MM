
// Expectation propagation for mixed-effects binomial regression

#include <RcppArmadillo.h>
#include <RcppNumerical.h>
#include <tuple>

// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::depends(RcppEigen)]]
// [[Rcpp::depends(RcppNumerical)]]

using namespace std;
using namespace R;
using namespace Rcpp;
using namespace arma;
using namespace Eigen;
using namespace Numer;

typedef Map<MatrixXd> MapMat;
typedef Map<VectorXd> MapVec;

vec vech_upper(mat A, int n) {
  // Extract upper triangular part of matrix as vector
  int size_x = n*(n + 1)/2;
  vec x = zeros(size_x);
  
  for (int i = 0; i < n; ++i) {
    x.subvec(i*(i + 1)/2, (i + 1)*(i + 2)/2 - 1) = A.submat(0, i, i, i);
  }
  
  return x;
}

double zeta_1(double x) {
  // First derivative of log(pnorm(x))
  if (x > -50) {
    return exp(dnorm(x, 0.0, 1.0, 1) - pnorm(x, 0.0, 1.0, 1, 1));
  } else {
    double x2 = pow(x, 2);
    return -x/(1 - 1/(x2 + 2) + 1/((x2 + 2)*(x2 + 4)) - 5/((x2 + 2)*(x2 + 4)*(x2 + 6)) + 9/((x2 + 2)*(x2 + 4)*(x2 + 6)*(x2 + 8)) - 129/((x2 + 2)*(x2 + 4)*(x2 + 6)*(x2 + 8)*(x2 + 10)));
  }
}

double zeta_2(double x) {
  // Second derivative of log(pnorm(x))
  return -zeta_1(x)*(x + zeta_1(x));
}

double log_sum_exp(vec x) {
  // LogSumExp function (vector)
  double x_max = x.max();
  return log(sum(exp(x - x_max))) + x_max;
}

double trap_unif(double delta_x, vec y) {
  // Uniform trapezoidal integration
  y(0) = 0.5*y(0);
  y.back() = 0.5*y.back();
  return delta_x*sum(y);
}

double log_trap_unif(double log_delta_x, vec log_y) {
  // Uniform trapezoidal integration on log scale
  log_y(0) = log_y(0) - log(2);
  log_y.back() = log_y.back() - log(2);
  return log_delta_x + log_sum_exp(log_y);
}

double log_h_f(double x, double y, double aleph, double mu, double Sigma, double eta) {
  // Unnormalised log tilted distribution for likelihood sites
  return eta*(lchoose(aleph, y) + y*pnorm(x, 0.0, 1.0, 1, 1) + (aleph - y)*pnorm(-x, 0.0, 1.0, 1, 1)) + dnorm(x, mu, sqrt(Sigma), 1);
}

double log_h_f_grad(double x, double y, double aleph, double mu, double Sigma, double eta) {
  // Unnormalised log tilted distribution for likelihood sites (gradient)
  return eta*(y*zeta_1(x) - (aleph - y)*zeta_1(-x)) - (x - mu)/Sigma;
}

double log_h_f_hess(double x, double y, double aleph, double mu, double Sigma, double eta) {
  // Unnormalised log tilted distribution for likelihood sites (Hessian)
  return eta*(y*zeta_2(x) + (aleph - y)*zeta_2(-x)) - 1/Sigma;
}

class LogHFObjective: public MFuncGrad {
private:
  double y;
  double aleph;
  double mu;
  double Sigma;
  double eta;
public:
  LogHFObjective(double y_, double aleph_, double mu_, double Sigma_, double eta_) : y(y_), aleph(aleph_), mu(mu_), Sigma(Sigma_), eta(eta_) {}
  
  double f_grad(Constvec& x, Refvec grad) {
    double x_0 = x(0);
    double f = -log_h_f(x_0, y, aleph, mu, Sigma, eta);
    grad(0) = -log_h_f_grad(x_0, y, aleph, mu, Sigma, eta);
    return f;
  }
};

tuple <double, double> h_mom_f(double y, double aleph, double mu, double Sigma, double eta, int n_grid, double mult) {
  // Unnormalised tilted distribution moments for likelihood sites
  LogHFObjective log_h_f_objective(y, aleph, mu, Sigma, eta);
  
  VectorXd x_est = VectorXd::Zero(1);
  x_est(0) = mu;
  double fopt;
  int status = optim_lbfgs(log_h_f_objective, x_est, fopt, 1000);
  if (status < 0) {
    stop("Failed to converge");
  }
  
  double l_mu = x_est(0);
  double l_Sigma = -(1/log_h_f_hess(l_mu, y, aleph, mu, Sigma, eta));
  
  vec x_vals = linspace(l_mu - mult*sqrt(l_Sigma), l_mu + mult*sqrt(l_Sigma), n_grid);
  vec log_y_0_vals = zeros(n_grid);
  
  for (int i = 0; i < n_grid; ++i) {
    log_y_0_vals(i) = log_h_f(x_vals(i), y, aleph, mu, Sigma, eta);
  }
  
  double log_i_h_0 = log_trap_unif(log(x_vals(1) - x_vals(0)), log_y_0_vals);
  
  vec y_0_vals_norm = zeros(n_grid);
  vec y_1_vals_norm = zeros(n_grid);
  vec y_2_vals_norm = zeros(n_grid);
  
  for (int i = 0; i < n_grid; ++i) {
    y_0_vals_norm(i) = exp(log_y_0_vals(i) - log_i_h_0);
    y_1_vals_norm(i) = x_vals(i)*y_0_vals_norm(i);
    y_2_vals_norm(i) = x_vals(i)*y_1_vals_norm(i);
  }
  
  double mu_h = trap_unif(x_vals(1) - x_vals(0), y_1_vals_norm);
  double Sigma_h = trap_unif(x_vals(1) - x_vals(0), y_2_vals_norm) - pow(mu_h, 2);
  
  return make_tuple(mu_h, Sigma_h);
}

tuple <vec, mat> h_mom_s_1(vec mu, mat Sigma, mat Psi) {
  // Unnormalised tilted distribution moments for random-effects sites (u component)
  mat Psi_inv = symmatu(inv_sympd(Psi));
  double tr_Psi_inv_Sigma_sum = 1 + trace(Psi_inv*Sigma) + dot(mu, Psi_inv*mu);
  vec mu_h = mu + (2/tr_Psi_inv_Sigma_sum)*Sigma*Psi_inv*mu;
  mat Sigma_h = symmatu(Sigma + mu*mu.t() + (2/tr_Psi_inv_Sigma_sum)*(Sigma*Psi_inv*Sigma + Sigma*Psi_inv*mu*mu.t() + mu*mu.t()*Psi_inv*Sigma) - mu_h*mu_h.t());
  return make_tuple(mu_h, Sigma_h);
}

// [[Rcpp::export]]
List ep(int N, int P, int L, int Q, vec y, vec aleph, mat X, mat Z_tilde, vec ll,
        double nu_Sigma, mat Psi_Sigma, vec mu_beta, mat Sigma_beta,
        double r_f_star, double Q_f_star, vec r_s_1, mat Q_s_1, double nu_s_2, mat Psi_s_2,
        double eta, double zeta, int min_passes, int max_passes,
        double thresh_1, double thresh_2, int n_grid, double mult, bool verbose) {
  // Expectation propagation for mixed-effects binomial regression
  double bmd_Q_f_star;
  double bmd_r_f_star;
  double bmd_Q_s_1;
  double bmd_r_s_1;
  double bmd_Psi_dot;
  double bmd_nu_dot;
  
  // Parameter initialisation
  vec Q_f_star_vals = zeros(N);
  vec r_f_star_vals = zeros(N);
  
  arma::cube Q_s_1_vals = zeros(Q, Q, L);
  mat r_s_1_vals = zeros(Q, L);
  
  arma::cube Psi_s_2_vals = zeros(Q, Q, L);
  vec nu_s_2_vals = zeros(L);
  
  arma::cube B_11 = zeros(Q, Q, L);
  mat B_12 = zeros(L*Q, P);
  mat B_22 = zeros(P, P);
  vec d_1 = zeros(L*Q);
  vec d_2 = zeros(P);
  
  mat Psi_dot = zeros(Q, Q);
  double nu_dot = 0;
  
  mat Q_beta = symmatu(inv_sympd(Sigma_beta));
  vec r_beta = Q_beta*mu_beta;
  
  B_22 = Q_beta;
  d_2 = r_beta;
  
  Psi_dot = Psi_Sigma;
  nu_dot = nu_Sigma;
  
  // Likelihood sites
  for (int n = 0; n < N; ++n) {
    int l = int(ll(n));
    
    Q_f_star_vals(n) = Q_f_star;
    r_f_star_vals(n) = r_f_star;
    
    vec A = zeros(Q + P);
    A.subvec(0, Q - 1) = Z_tilde.row(n).t();
    A.subvec(Q, Q + P - 1) = X.row(n).t();
    
    mat AQAT = Q_f_star*A*A.t();
    vec Ar = r_f_star*A;
    
    B_11.slice(l) += AQAT.submat(0, 0, Q - 1, Q - 1);
    B_12.submat(l*Q, 0, (l + 1)*Q - 1, P - 1) += AQAT.submat(0, Q, Q - 1, Q + P - 1);
    B_22 += AQAT.submat(Q, Q, Q + P - 1, Q + P - 1);
    d_1.subvec(l*Q, (l + 1)*Q - 1) += Ar.subvec(0, Q - 1);
    d_2 += Ar.subvec(Q, Q + P - 1);
  }
  
  // Random-effects sites (u component)
  for (int l = 0; l < L; ++l) {
    Q_s_1_vals.slice(l) = Q_s_1;
    r_s_1_vals.col(l) = r_s_1;
    
    B_11.slice(l) += Q_s_1;
    d_1.subvec(l*Q, (l + 1)*Q - 1) += r_s_1;
  }
  
  // Random-effects sites (Sigma component)
  for (int l = 0; l < L; ++l) {
    Psi_s_2_vals.slice(l) = Psi_s_2;
    nu_s_2_vals(l) = nu_s_2;
    
    Psi_dot += Psi_s_2;
    nu_dot += nu_s_2 + (Q + 1);
  }
  
  mat B_12_til = zeros(L*Q, P);
  for (int l = 0; l < L; ++l) {
    B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1) = symmatu(inv_sympd(B_11.slice(l)))*B_12.submat(l*Q, 0, (l + 1)*Q - 1, P - 1);
  }
  
  vec d_1_til = B_12_til.t()*d_1;
  mat B_12_bar = B_12.t()*B_12_til;
  mat S = B_22 - B_12_bar;
  mat S_inv = symmatu(inv(S));
  
  // Main EP loop
  for (int pass = 0; pass < max_passes; ++pass) {
    // Delta initialisation
    vec deltas_Q_f_star = zeros(N);
    vec deltas_r_f_star = zeros(N);
    vec deltas_Q_s_1 = zeros(L);
    vec deltas_r_s_1 = zeros(L);
    
    // New global parameters
    arma::cube B_11_new = zeros(Q, Q, L);
    mat B_12_new = zeros(L*Q, P);
    mat B_22_new = zeros(P, P);
    vec d_1_new = zeros(L*Q);
    vec d_2_new = zeros(P);
    
    B_22_new = Q_beta;
    d_2_new = r_beta;
    
    if (verbose) {
      Rcout << "---- Current pass: " << pass << " ----\n";
    }
    
    for (int k = 0; k < N + L; ++k) {
      if (k < N) {
        // Likelihood sites
        int n = k;
        int l = int(ll(n));
        
        vec A = zeros(Q + P);
        A.subvec(0, Q - 1) = Z_tilde.row(n).t();
        A.subvec(Q, Q + P - 1) = X.row(n).t();
        
        mat Sigma_dot_alpha = zeros(Q + P, Q + P);
        Sigma_dot_alpha.submat(0, 0, Q - 1, Q - 1) = symmatu(inv_sympd(B_11.slice(l))) + B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1)*S_inv*B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1).t();
        Sigma_dot_alpha.submat(0, Q, Q - 1, Q + P - 1) = -B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1)*S_inv;
        Sigma_dot_alpha.submat(Q, 0, Q + P - 1, Q - 1) = Sigma_dot_alpha.submat(0, Q, Q - 1, Q + P - 1).t();
        Sigma_dot_alpha.submat(Q, Q, Q + P - 1, Q + P - 1) = S_inv;
        
        vec mu_dot_alpha = zeros(Q + P);
        mu_dot_alpha.subvec(0, Q - 1) = symmatu(inv_sympd(B_11.slice(l)))*d_1.subvec(l*Q, (l + 1)*Q - 1) - B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1)*S_inv*(d_2 - d_1_til);
        mu_dot_alpha.subvec(Q, Q + P - 1) = S_inv*(d_2 - d_1_til);
        
        double Sigma_dot_star = dot(A, Sigma_dot_alpha*A);
        double mu_dot_star = dot(A, mu_dot_alpha);
        
        double Q_dot_star = 1/Sigma_dot_star;
        double r_dot_star = Q_dot_star*mu_dot_star;
        
        double Q_cav_star = Q_dot_star - eta*Q_f_star_vals(n);
        double r_cav_star = r_dot_star - eta*r_f_star_vals(n);
        
        if (Q_cav_star <= 0) {
          mat AQAT = Q_f_star_vals(n)*A*A.t();
          vec Ar = r_f_star_vals(n)*A;
          
          B_11_new.slice(l) += AQAT.submat(0, 0, Q - 1, Q - 1);
          B_12_new.submat(l*Q, 0, (l + 1)*Q - 1, P - 1) += AQAT.submat(0, Q, Q - 1, Q + P - 1);
          B_22_new += AQAT.submat(Q, Q, Q + P - 1, Q + P - 1);
          d_1_new.subvec(l*Q, (l + 1)*Q - 1) += Ar.subvec(0, Q - 1);
          d_2_new += Ar.subvec(Q, Q + P - 1);
          
          continue;
        }
        
        double Sigma_cav_star = 1/Q_cav_star;
        double mu_cav_star = Sigma_cav_star*r_cav_star;
        
        tuple <double, double> h_mom_f_res = h_mom_f(y(n), aleph(n), mu_cav_star, Sigma_cav_star, eta, n_grid, mult);
        double Sigma_h_star = get<1>(h_mom_f_res);
        double mu_h_star = get<0>(h_mom_f_res);
        
        double Q_h_star = 1/Sigma_h_star;
        double r_h_star = Q_h_star*mu_h_star;
        
        double Q_new_star = (1 - zeta)*Q_f_star_vals(n) + (zeta/eta)*(Q_h_star - Q_cav_star);
        double r_new_star = (1 - zeta)*r_f_star_vals(n) + (zeta/eta)*(r_h_star - r_cav_star);
        
        double Q_dif_star = Q_new_star - Q_f_star_vals(n);
        double r_dif_star = r_new_star - r_f_star_vals(n);
        
        deltas_Q_f_star(n) = abs(Q_dif_star);
        deltas_r_f_star(n) = abs(r_dif_star);
        
        Q_f_star_vals(n) = Q_new_star;
        r_f_star_vals(n) = r_new_star;
        
        mat AQAT = Q_new_star*A*A.t();
        vec Ar = r_new_star*A;
        
        B_11_new.slice(l) += AQAT.submat(0, 0, Q - 1, Q - 1);
        B_12_new.submat(l*Q, 0, (l + 1)*Q - 1, P - 1) += AQAT.submat(0, Q, Q - 1, Q + P - 1);
        B_22_new += AQAT.submat(Q, Q, Q + P - 1, Q + P - 1);
        d_1_new.subvec(l*Q, (l + 1)*Q - 1) += Ar.subvec(0, Q - 1);
        d_2_new += Ar.subvec(Q, Q + P - 1);
      } else {
        // Random-effects sites (u component)
        int l = k - N;
        
        mat Psi_cav = Psi_dot - Psi_s_2_vals.slice(l);
        double nu_cav = nu_dot - nu_s_2_vals(l) - (Q + 1);
        
        mat Sigma_dot_u = symmatu(inv_sympd(B_11.slice(l))) + B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1)*S_inv*B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1).t();
        vec mu_dot_u = symmatu(inv_sympd(B_11.slice(l)))*d_1.subvec(l*Q, (l + 1)*Q - 1) - B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1)*S_inv*(d_2 - d_1_til);
        
        mat Q_dot_u = symmatu(inv_sympd(Sigma_dot_u));
        vec r_dot_u = Q_dot_u*mu_dot_u;
        
        mat Q_cav = Q_dot_u + (2/(nu_cav + 1))*Q_s_1_vals.slice(l);
        vec r_cav = r_dot_u + (2/(nu_cav + 1))*r_s_1_vals.col(l);
        
        vec Q_cav_eigenvals = eig_sym(Q_cav);
        vec Psi_cav_eigenvals = eig_sym(Psi_cav);
        
        if (min(Q_cav_eigenvals) <= 0 || min(Psi_cav_eigenvals) <= 0 || nu_cav <= Q - 1) {
          B_11_new.slice(l) += Q_s_1_vals.slice(l);
          d_1_new.subvec(l*Q, (l + 1)*Q - 1) += r_s_1_vals.col(l);
          
          continue;
        }
        
        mat Sigma_cav = symmatu(inv_sympd(Q_cav));
        vec mu_cav = Sigma_cav*r_cav;
        
        tuple <vec, mat> h_mom_s_1_res = h_mom_s_1(mu_cav, Sigma_cav, Psi_cav);
        mat Sigma_h = get<1>(h_mom_s_1_res);
        vec mu_h = get<0>(h_mom_s_1_res);
        
        mat Q_h = symmatu(inv_sympd(Sigma_h));
        vec r_h = Q_h*mu_h;
        
        mat Q_new = (1 - zeta)*Q_s_1_vals.slice(l) - 0.5*zeta*(nu_cav + 1)*(Q_h - Q_cav);
        vec r_new = (1 - zeta)*r_s_1_vals.col(l) - 0.5*zeta*(nu_cav + 1)*(r_h - r_cav);
        
        mat Q_dif = Q_new - Q_s_1_vals.slice(l);
        vec r_dif = r_new - r_s_1_vals.col(l);
        
        deltas_Q_s_1(l) = norm(Q_dif, "fro");
        deltas_r_s_1(l) = norm(r_dif, 2);
        
        Q_s_1_vals.slice(l) = Q_new;
        r_s_1_vals.col(l) = r_new;
        
        B_11_new.slice(l) += Q_new;
        d_1_new.subvec(l*Q, (l + 1)*Q - 1) += r_new;
      }
    }
    
    // Update global parameters
    B_11 = B_11_new;
    B_12 = B_12_new;
    B_22 = B_22_new;
    d_1 = d_1_new;
    d_2 = d_2_new;
    
    B_12_til = zeros(L*Q, P);
    for (int l = 0; l < L; ++l) {
      B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1) = symmatu(inv_sympd(B_11.slice(l)))*B_12.submat(l*Q, 0, (l + 1)*Q - 1, P - 1);
    }
    
    d_1_til = B_12_til.t()*d_1;
    B_12_bar = B_12.t()*B_12_til;
    S = B_22 - B_12_bar;
    S_inv = symmatu(inv(S));
    
    // Moment propagation step
    arma::cube u_Sigma = zeros(Q, Q, L);
    mat u_mu = zeros(Q, L);
    
    for (int l = 0; l < L; ++l) {
      u_Sigma.slice(l) = symmatu(inv_sympd(B_11.slice(l))) + B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1)*S_inv*B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1).t();
      u_mu.col(l) = symmatu(inv_sympd(B_11.slice(l)))*d_1.subvec(l*Q, (l + 1)*Q - 1) - B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1)*S_inv*(d_2 - d_1_til);
    }
    
    mat sum_u_Sigma = sum(u_Sigma, 2);
    mat Omega = (Psi_Sigma + sum_u_Sigma + u_mu*u_mu.t())/(nu_Sigma + L - Q - 1);
    
    double outer_sum = 0;
    
    for (int i = 0; i < Q; ++i) {
      double inner_sum = 0;
      
      for (int l = 0; l < L; ++l) {
        outer_sum += 2*pow(u_Sigma.slice(l)(i, i), 2) + 4*u_Sigma.slice(l)(i, i)*pow(u_mu.col(l)(i), 2);
        inner_sum += u_Sigma.slice(l)(i, i) + pow(u_mu.col(l)(i), 2);
      }
      
      outer_sum += pow(Psi_Sigma(i, i) + inner_sum, 2);
    }
    
    double omega = (2/(pow(nu_Sigma + L - Q - 1, 2)*(nu_Sigma + L - Q - 3)))*outer_sum;
    
    double nu_dot_new = 2*sum(pow(Omega.diag(), 2))/omega + Q + 3;
    mat Psi_dot_new = (nu_dot_new - Q - 1)*Omega;
    
    mat Psi_dot_dif = Psi_dot_new - Psi_dot;
    double nu_dot_dif = nu_dot_new - nu_dot;
    
    double delta_Psi_dot = norm(Psi_dot_dif, "fro");
    double delta_nu_dot = abs(nu_dot_dif);
    
    Psi_dot = Psi_dot_new;
    nu_dot = nu_dot_new;
    
    for (int l = 0; l < L; ++l) {
      Psi_s_2_vals.slice(l) = (Psi_dot - Psi_Sigma)/L;
      nu_s_2_vals(l) = (nu_dot - nu_Sigma)/L - (Q + 1);
    }
    
    if (pass <= 3) {
      double md_Q_f_star = max(deltas_Q_f_star);
      double md_r_f_star = max(deltas_r_f_star);
      double md_Q_s_1 = max(deltas_Q_s_1);
      double md_r_s_1 = max(deltas_r_s_1);
      double md_Psi_dot = delta_Psi_dot;
      double md_nu_dot = delta_nu_dot;
      
      if (verbose) {
        Rcout << "Maximum delta for Q_f_star: " << md_Q_f_star << '\n';
        Rcout << "Maximum delta for r_f_star: " << md_r_f_star << '\n';
        Rcout << "Maximum delta for Q_s_1: " << md_Q_s_1 << '\n';
        Rcout << "Maximum delta for r_s_1: " << md_r_s_1 << '\n';
        Rcout << "Maximum delta for Psi_dot: " << md_Psi_dot << '\n';
        Rcout << "Maximum delta for nu_dot: " << md_nu_dot << '\n';
      }
      
      // Baseline maximum deltas
      bmd_Q_f_star += 0.25*md_Q_f_star;
      bmd_r_f_star += 0.25*md_r_f_star;
      bmd_Q_s_1 += 0.25*md_Q_s_1;
      bmd_r_s_1 += 0.25*md_r_s_1;
      bmd_Psi_dot += 0.25*md_Psi_dot;
      bmd_nu_dot += 0.25*md_nu_dot;
      
      continue;
    }
    
    double md_Q_f_star = max(deltas_Q_f_star);
    double md_r_f_star = max(deltas_r_f_star);
    double md_Q_s_1 = max(deltas_Q_s_1);
    double md_r_s_1 = max(deltas_r_s_1);
    double md_Psi_dot = delta_Psi_dot;
    double md_nu_dot = delta_nu_dot;
    
    if (verbose) {
      Rcout << "Maximum delta for Q_f_star: " << md_Q_f_star << '\n';
      Rcout << "Maximum delta for r_f_star: " << md_r_f_star << '\n';
      Rcout << "Maximum delta for Q_s_1: " << md_Q_s_1 << '\n';
      Rcout << "Maximum delta for r_s_1: " << md_r_s_1 << '\n';
      Rcout << "Maximum delta for Psi_dot: " << md_Psi_dot << '\n';
      Rcout << "Maximum delta for nu_dot: " << md_nu_dot << '\n';
    }
    
    if (thresh_1*bmd_Q_f_star > md_Q_f_star && thresh_1*bmd_r_f_star > md_r_f_star && thresh_1*bmd_Q_s_1 > md_Q_s_1 && thresh_1*bmd_r_s_1 > md_r_s_1 && thresh_2*bmd_Psi_dot > md_Psi_dot && thresh_2*bmd_nu_dot > md_nu_dot && pass >= min_passes - 1) {
      if (verbose) {
        Rcout << "EP has converged; stopping EP\n";
      }
      
      break;
    }
  }
  
  // Return natural parameters
  return List::create(_["B_11"] = B_11, _["B_12"] = B_12, _["B_22"] = B_22, _["d_1"] = d_1, _["d_2"] = d_2, _["nu_dot"] = nu_dot, _["Psi_dot"] = Psi_dot,
                      _["B_12_til"] = B_12_til, _["d_1_til"] = d_1_til, _["B_12_bar"] = B_12_bar, _["S"] = S, _["S_inv"] = S_inv);
}

// [[Rcpp::export]]
List ep_get_marginals(int N, int P, int L, int Q, arma::cube B_11, vec d_1, vec d_2, mat B_12_til, vec d_1_til, mat S_inv) {
  // Expectation propagation for mixed-effects binomial regression
  // Compute one-dimensional marginals from EP approximation for theta
  vec mu = zeros(L*Q + P);
  for (int l = 0; l < L; ++l) {
    mu.subvec(l*Q, (l + 1)*Q - 1) = symmatu(inv_sympd(B_11.slice(l)))*d_1.subvec(l*Q, (l + 1)*Q - 1);
  }
  mu.subvec(0, L*Q - 1) += -B_12_til*S_inv*(d_2 - d_1_til);
  mu.subvec(L*Q, L*Q + P - 1) = S_inv*(d_2 - d_1_til);
  
  vec Sigma = zeros(L*Q + P);
  for (int l = 0; l < L; ++l) {
    mat D = symmatu(inv_sympd(B_11.slice(l))) + B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1)*S_inv*B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1).t();
    Sigma.subvec(l*Q, (l + 1)*Q - 1) = D.diag();
  }
  Sigma.subvec(L*Q, L*Q + P - 1) = S_inv.diag();
  
  return List::create(_["mu"] = mu, _["Sigma"] = Sigma);
}

// [[Rcpp::export]]
mat ep_get_samples(int N, int P, int L, int Q, arma::cube B_11, vec d_1, vec d_2, mat B_12_til, vec d_1_til, mat S, double nu_dot, mat Psi_dot, int M) {
  // Expectation propagation for mixed-effects binomial regression
  // Generate samples from EP approximation
  
  // Samples for theta
  mat L_S = chol(S, "lower");
  mat L_S_inv = inv(L_S);
  
  vec L_Q_inv_r_1 = zeros(L*Q);
  for (int l = 0; l < L; ++l) {
    L_Q_inv_r_1.subvec(l*Q, (l + 1)*Q - 1) = inv(chol(B_11.slice(l), "lower"))*d_1.subvec(l*Q, (l + 1)*Q - 1);
  }
  vec L_Q_inv_r_2 = L_S_inv*(d_2 - d_1_til);
  
  vec L_S_inv_t_v_2 = L_S_inv.t()*L_Q_inv_r_2;
  
  vec mu_1 = zeros(L*Q);
  for (int l = 0; l < L; ++l) {
    mu_1.subvec(l*Q, (l + 1)*Q - 1) = inv(chol(B_11.slice(l), "lower")).t()*L_Q_inv_r_1.subvec(l*Q, (l + 1)*Q - 1);
  }
  mu_1 += -B_12_til*L_S_inv_t_v_2;
  vec mu_2 = L_S_inv_t_v_2;
  
  mat theta_samples = zeros(M, L*Q + P);
  for (int m = 0; m < M; ++m) {
    vec z_1 = zeros(L*Q);
    vec z_2 = zeros(P);
    
    for (int i = 0; i < L*Q; ++i) {
      z_1(i) = rnorm(0.0, 1.0);
    }
    
    for (int i = 0; i < P; ++i) {
      z_2(i) = rnorm(0.0, 1.0);
    }
    
    vec L_S_inv_t_z_2 = L_S_inv.t()*z_2;
    
    for (int l = 0; l < L; ++l) {
      theta_samples.submat(m, l*Q, m, (l + 1)*Q - 1) = z_1.subvec(l*Q, (l + 1)*Q - 1).t()*inv(chol(B_11.slice(l), "lower"));
    }
    theta_samples.submat(m, 0, m, L*Q - 1) += (mu_1 - B_12_til*L_S_inv_t_z_2).t();
    theta_samples.submat(m, L*Q, m, L*Q + P - 1) = (mu_2 + L_S_inv_t_z_2).t();
  }
  
  // Samples for Sigma
  Environment env("package:CholWishart");
  Function rInvWishart_r = env["rInvWishart"];
  
  mat Sigma_samples = zeros(M, Q*(Q + 1)/2);
  
  for (int m = 0; m < M; ++m) {
    NumericVector Sigma_vec = rInvWishart_r(_["n"] = 1, _["df"] = nu_dot, _["S"] = Psi_dot);
    mat Sigma_mat = zeros(Q, Q);
    
    for (int i = 0; i < Q; ++i) {
      for (int j = 0; j < Q; ++j) {
        Sigma_mat(i, j) = Sigma_vec(i + Q*j);
      }
    }
    
    Sigma_samples.row(m) = vech_upper(Sigma_mat, Q).t();
  }
  
  return join_rows(theta_samples, Sigma_samples);
}

// [[Rcpp::export]]
List ep_ns(int N, int P, int L, int Q, vec y, vec aleph, mat X, mat Z_tilde, vec ll,
           double nu_Sigma, mat Psi_Sigma, vec mu_beta, mat Sigma_beta,
           double r_f_star, double Q_f_star, vec r_s_1, mat Q_s_1, double nu_s_2, mat Psi_s_2,
           double eta, double zeta, int min_passes, int max_passes,
           double thresh_1, double thresh_2, int n_grid, double mult, bool verbose) {
  // Expectation propagation for mixed-effects binomial regression (non-sparse)
  double bmd_Q_f_star;
  double bmd_r_f_star;
  double bmd_Q_s_1;
  double bmd_r_s_1;
  double bmd_Psi_dot;
  double bmd_nu_dot;
  
  // Parameter initialisation
  vec Q_f_star_vals = zeros(N);
  vec r_f_star_vals = zeros(N);
  
  arma::cube Q_s_1_vals = zeros(Q, Q, L);
  mat r_s_1_vals = zeros(Q, L);
  
  arma::cube Psi_s_2_vals = zeros(Q, Q, L);
  vec nu_s_2_vals = zeros(L);
  
  mat Q_dot = zeros(L*Q + P, L*Q + P);
  vec r_dot = zeros(L*Q + P);
  
  mat Psi_dot = zeros(Q, Q);
  double nu_dot = 0;
  
  mat Q_beta = symmatu(inv_sympd(Sigma_beta));
  vec r_beta = Q_beta*mu_beta;
  
  Q_dot.submat(L*Q, L*Q, L*Q + P - 1, L*Q + P - 1) = Q_beta;
  r_dot.subvec(L*Q, L*Q + P - 1) = r_beta;
  
  Psi_dot = Psi_Sigma;
  nu_dot = nu_Sigma;
  
  // Likelihood sites
  for (int n = 0; n < N; ++n) {
    int l = int(ll(n));
    
    Q_f_star_vals(n) = Q_f_star;
    r_f_star_vals(n) = r_f_star;
    
    vec A = zeros(Q + P);
    A.subvec(0, Q - 1) = Z_tilde.row(n).t();
    A.subvec(Q, Q + P - 1) = X.row(n).t();
    
    mat AQAT = Q_f_star*A*A.t();
    vec Ar = r_f_star*A;
    
    Q_dot.submat(l*Q, l*Q, (l + 1)*Q - 1, (l + 1)*Q - 1) += AQAT.submat(0, 0, Q - 1, Q - 1);
    Q_dot.submat(l*Q, L*Q, (l + 1)*Q - 1, L*Q + P - 1) += AQAT.submat(0, Q, Q - 1, Q + P - 1);
    Q_dot.submat(L*Q, l*Q, L*Q + P - 1, (l + 1)*Q - 1) += AQAT.submat(Q, 0, Q + P - 1, Q - 1);
    Q_dot.submat(L*Q, L*Q, L*Q + P - 1, L*Q + P - 1) += AQAT.submat(Q, Q, Q + P - 1, Q + P - 1);
    r_dot.subvec(l*Q, (l + 1)*Q - 1) += Ar.subvec(0, Q - 1);
    r_dot.subvec(L*Q, L*Q + P - 1) += Ar.subvec(Q, Q + P - 1);
  }
  
  // Random-effects sites (u component)
  for (int l = 0; l < L; ++l) {
    Q_s_1_vals.slice(l) = Q_s_1;
    r_s_1_vals.col(l) = r_s_1;
    
    Q_dot.submat(l*Q, l*Q, (l + 1)*Q - 1, (l + 1)*Q - 1) += Q_s_1;
    r_dot.subvec(l*Q, (l + 1)*Q - 1) += r_s_1;
  }
  
  // Random-effects sites (Sigma component)
  for (int l = 0; l < L; ++l) {
    Psi_s_2_vals.slice(l) = Psi_s_2;
    nu_s_2_vals(l) = nu_s_2;
    
    Psi_dot += Psi_s_2;
    nu_dot += nu_s_2 + (Q + 1);
  }
  
  mat Sigma_dot = symmatu(inv_sympd(Q_dot));
  vec mu_dot = Sigma_dot*r_dot;
  
  // Main EP loop
  for (int pass = 0; pass < max_passes; ++pass) {
    // Delta initialisation
    vec deltas_Q_f_star = zeros(N);
    vec deltas_r_f_star = zeros(N);
    vec deltas_Q_s_1 = zeros(L);
    vec deltas_r_s_1 = zeros(L);
    
    // New global parameters
    mat Q_dot_new = zeros(L*Q + P, L*Q + P);
    vec r_dot_new = zeros(L*Q + P);
    
    Q_dot_new.submat(L*Q, L*Q, L*Q + P - 1, L*Q + P - 1) = Q_beta;
    r_dot_new.subvec(L*Q, L*Q + P - 1) = r_beta;
    
    if (verbose) {
      Rcout << "---- Current pass: " << pass << " ----\n";
    }
    
    for (int k = 0; k < N + L; ++k) {
      if (k < N) {
        // Likelihood sites
        int n = k;
        int l = int(ll(n));
        
        vec A = zeros(Q + P);
        A.subvec(0, Q - 1) = Z_tilde.row(n).t();
        A.subvec(Q, Q + P - 1) = X.row(n).t();
        
        mat Sigma_dot_alpha = zeros(Q + P, Q + P);
        Sigma_dot_alpha.submat(0, 0, Q - 1, Q - 1) = Sigma_dot.submat(l*Q, l*Q, (l + 1)*Q - 1, (l + 1)*Q - 1);
        Sigma_dot_alpha.submat(0, Q, Q - 1, Q + P - 1) = Sigma_dot.submat(l*Q, L*Q, (l + 1)*Q - 1, L*Q + P - 1);
        Sigma_dot_alpha.submat(Q, 0, Q + P - 1, Q - 1) = Sigma_dot_alpha.submat(0, Q, Q - 1, Q + P - 1).t();
        Sigma_dot_alpha.submat(Q, Q, Q + P - 1, Q + P - 1) = Sigma_dot.submat(L*Q, L*Q, L*Q + P - 1, L*Q + P - 1);
        
        vec mu_dot_alpha = zeros(Q + P);
        mu_dot_alpha.subvec(0, Q - 1) = mu_dot.subvec(l*Q, (l + 1)*Q - 1);
        mu_dot_alpha.subvec(Q, Q + P - 1) = mu_dot.subvec(L*Q, L*Q + P - 1);
        
        double Sigma_dot_star = dot(A, Sigma_dot_alpha*A);
        double mu_dot_star = dot(A, mu_dot_alpha);
        
        double Q_dot_star = 1/Sigma_dot_star;
        double r_dot_star = Q_dot_star*mu_dot_star;
        
        double Q_cav_star = Q_dot_star - eta*Q_f_star_vals(n);
        double r_cav_star = r_dot_star - eta*r_f_star_vals(n);
        
        if (Q_cav_star <= 0) {
          mat AQAT = Q_f_star_vals(n)*A*A.t();
          vec Ar = r_f_star_vals(n)*A;
          
          Q_dot_new.submat(l*Q, l*Q, (l + 1)*Q - 1, (l + 1)*Q - 1) += AQAT.submat(0, 0, Q - 1, Q - 1);
          Q_dot_new.submat(l*Q, L*Q, (l + 1)*Q - 1, L*Q + P - 1) += AQAT.submat(0, Q, Q - 1, Q + P - 1);
          Q_dot_new.submat(L*Q, l*Q, L*Q + P - 1, (l + 1)*Q - 1) += AQAT.submat(Q, 0, Q + P - 1, Q - 1);
          Q_dot_new.submat(L*Q, L*Q, L*Q + P - 1, L*Q + P - 1) += AQAT.submat(Q, Q, Q + P - 1, Q + P - 1);
          r_dot_new.subvec(l*Q, (l + 1)*Q - 1) += Ar.subvec(0, Q - 1);
          r_dot_new.subvec(L*Q, L*Q + P - 1) += Ar.subvec(Q, Q + P - 1);
          
          continue;
        }
        
        double Sigma_cav_star = 1/Q_cav_star;
        double mu_cav_star = Sigma_cav_star*r_cav_star;
        
        tuple <double, double> h_mom_f_res = h_mom_f(y(n), aleph(n), mu_cav_star, Sigma_cav_star, eta, n_grid, mult);
        double Sigma_h_star = get<1>(h_mom_f_res);
        double mu_h_star = get<0>(h_mom_f_res);
        
        double Q_h_star = 1/Sigma_h_star;
        double r_h_star = Q_h_star*mu_h_star;
        
        double Q_new_star = (1 - zeta)*Q_f_star_vals(n) + (zeta/eta)*(Q_h_star - Q_cav_star);
        double r_new_star = (1 - zeta)*r_f_star_vals(n) + (zeta/eta)*(r_h_star - r_cav_star);
        
        double Q_dif_star = Q_new_star - Q_f_star_vals(n);
        double r_dif_star = r_new_star - r_f_star_vals(n);
        
        deltas_Q_f_star(n) = abs(Q_dif_star);
        deltas_r_f_star(n) = abs(r_dif_star);
        
        Q_f_star_vals(n) = Q_new_star;
        r_f_star_vals(n) = r_new_star;
        
        mat AQAT = Q_new_star*A*A.t();
        vec Ar = r_new_star*A;
        
        Q_dot_new.submat(l*Q, l*Q, (l + 1)*Q - 1, (l + 1)*Q - 1) += AQAT.submat(0, 0, Q - 1, Q - 1);
        Q_dot_new.submat(l*Q, L*Q, (l + 1)*Q - 1, L*Q + P - 1) += AQAT.submat(0, Q, Q - 1, Q + P - 1);
        Q_dot_new.submat(L*Q, l*Q, L*Q + P - 1, (l + 1)*Q - 1) += AQAT.submat(Q, 0, Q + P - 1, Q - 1);
        Q_dot_new.submat(L*Q, L*Q, L*Q + P - 1, L*Q + P - 1) += AQAT.submat(Q, Q, Q + P - 1, Q + P - 1);
        r_dot_new.subvec(l*Q, (l + 1)*Q - 1) += Ar.subvec(0, Q - 1);
        r_dot_new.subvec(L*Q, L*Q + P - 1) += Ar.subvec(Q, Q + P - 1);
      } else {
        // Random-effects sites (u component)
        int l = k - N;
        
        mat Psi_cav = Psi_dot - Psi_s_2_vals.slice(l);
        double nu_cav = nu_dot - nu_s_2_vals(l) - (Q + 1);
        
        mat Sigma_dot_u = Sigma_dot.submat(l*Q, l*Q, (l + 1)*Q - 1, (l + 1)*Q - 1);
        vec mu_dot_u = mu_dot.subvec(l*Q, (l + 1)*Q - 1);
        
        mat Q_dot_u = symmatu(inv_sympd(Sigma_dot_u));
        vec r_dot_u = Q_dot_u*mu_dot_u;
        
        mat Q_cav = Q_dot_u + (2/(nu_cav + 1))*Q_s_1_vals.slice(l);
        vec r_cav = r_dot_u + (2/(nu_cav + 1))*r_s_1_vals.col(l);
        
        vec Q_cav_eigenvals = eig_sym(Q_cav);
        vec Psi_cav_eigenvals = eig_sym(Psi_cav);
        
        if (min(Q_cav_eigenvals) <= 0 || min(Psi_cav_eigenvals) <= 0 || nu_cav <= Q - 1) {
          Q_dot_new.submat(l*Q, l*Q, (l + 1)*Q - 1, (l + 1)*Q - 1) += Q_s_1_vals.slice(l);
          r_dot_new.subvec(l*Q, (l + 1)*Q - 1) += r_s_1_vals.col(l);
          
          continue;
        }
        
        mat Sigma_cav = symmatu(inv_sympd(Q_cav));
        vec mu_cav = Sigma_cav*r_cav;
        
        tuple <vec, mat> h_mom_s_1_res = h_mom_s_1(mu_cav, Sigma_cav, Psi_cav);
        mat Sigma_h = get<1>(h_mom_s_1_res);
        vec mu_h = get<0>(h_mom_s_1_res);
        
        mat Q_h = symmatu(inv_sympd(Sigma_h));
        vec r_h = Q_h*mu_h;
        
        mat Q_new = (1 - zeta)*Q_s_1_vals.slice(l) - 0.5*zeta*(nu_cav + 1)*(Q_h - Q_cav);
        vec r_new = (1 - zeta)*r_s_1_vals.col(l) - 0.5*zeta*(nu_cav + 1)*(r_h - r_cav);
        
        mat Q_dif = Q_new - Q_s_1_vals.slice(l);
        vec r_dif = r_new - r_s_1_vals.col(l);
        
        deltas_Q_s_1(l) = norm(Q_dif, "fro");
        deltas_r_s_1(l) = norm(r_dif, 2);
        
        Q_s_1_vals.slice(l) = Q_new;
        r_s_1_vals.col(l) = r_new;
        
        Q_dot_new.submat(l*Q, l*Q, (l + 1)*Q - 1, (l + 1)*Q - 1) += Q_new;
        r_dot_new.subvec(l*Q, (l + 1)*Q - 1) += r_new;
      }
    }
    
    // Update global parameters
    Q_dot = Q_dot_new;
    r_dot = r_dot_new;
    
    Sigma_dot = symmatu(inv_sympd(Q_dot));
    mu_dot = Sigma_dot*r_dot;
    
    // Moment propagation step
    arma::cube u_Sigma = zeros(Q, Q, L);
    mat u_mu = zeros(Q, L);
    
    for (int l = 0; l < L; ++l) {
      u_Sigma.slice(l) = Sigma_dot.submat(l*Q, l*Q, (l + 1)*Q - 1, (l + 1)*Q - 1);
      u_mu.col(l) = mu_dot.subvec(l*Q, (l + 1)*Q - 1);
    }
    
    mat sum_u_Sigma = sum(u_Sigma, 2);
    mat Omega = (Psi_Sigma + sum_u_Sigma + u_mu*u_mu.t())/(nu_Sigma + L - Q - 1);
    
    double outer_sum = 0;
    
    for (int i = 0; i < Q; ++i) {
      double inner_sum = 0;
      
      for (int l = 0; l < L; ++l) {
        outer_sum += 2*pow(u_Sigma.slice(l)(i, i), 2) + 4*u_Sigma.slice(l)(i, i)*pow(u_mu.col(l)(i), 2);
        inner_sum += u_Sigma.slice(l)(i, i) + pow(u_mu.col(l)(i), 2);
      }
      
      outer_sum += pow(Psi_Sigma(i, i) + inner_sum, 2);
    }
    
    double omega = (2/(pow(nu_Sigma + L - Q - 1, 2)*(nu_Sigma + L - Q - 3)))*outer_sum;
    
    double nu_dot_new = 2*sum(pow(Omega.diag(), 2))/omega + Q + 3;
    mat Psi_dot_new = (nu_dot_new - Q - 1)*Omega;
    
    mat Psi_dot_dif = Psi_dot_new - Psi_dot;
    double nu_dot_dif = nu_dot_new - nu_dot;
    
    double delta_Psi_dot = norm(Psi_dot_dif, "fro");
    double delta_nu_dot = abs(nu_dot_dif);
    
    Psi_dot = Psi_dot_new;
    nu_dot = nu_dot_new;
    
    for (int l = 0; l < L; ++l) {
      Psi_s_2_vals.slice(l) = (Psi_dot - Psi_Sigma)/L;
      nu_s_2_vals(l) = (nu_dot - nu_Sigma)/L - (Q + 1);
    }
    
    if (pass <= 3) {
      double md_Q_f_star = max(deltas_Q_f_star);
      double md_r_f_star = max(deltas_r_f_star);
      double md_Q_s_1 = max(deltas_Q_s_1);
      double md_r_s_1 = max(deltas_r_s_1);
      double md_Psi_dot = delta_Psi_dot;
      double md_nu_dot = delta_nu_dot;
      
      if (verbose) {
        Rcout << "Maximum delta for Q_f_star: " << md_Q_f_star << '\n';
        Rcout << "Maximum delta for r_f_star: " << md_r_f_star << '\n';
        Rcout << "Maximum delta for Q_s_1: " << md_Q_s_1 << '\n';
        Rcout << "Maximum delta for r_s_1: " << md_r_s_1 << '\n';
        Rcout << "Maximum delta for Psi_dot: " << md_Psi_dot << '\n';
        Rcout << "Maximum delta for nu_dot: " << md_nu_dot << '\n';
      }
      
      // Baseline maximum deltas
      bmd_Q_f_star += 0.25*md_Q_f_star;
      bmd_r_f_star += 0.25*md_r_f_star;
      bmd_Q_s_1 += 0.25*md_Q_s_1;
      bmd_r_s_1 += 0.25*md_r_s_1;
      bmd_Psi_dot += 0.25*md_Psi_dot;
      bmd_nu_dot += 0.25*md_nu_dot;
      
      continue;
    }
    
    double md_Q_f_star = max(deltas_Q_f_star);
    double md_r_f_star = max(deltas_r_f_star);
    double md_Q_s_1 = max(deltas_Q_s_1);
    double md_r_s_1 = max(deltas_r_s_1);
    double md_Psi_dot = delta_Psi_dot;
    double md_nu_dot = delta_nu_dot;
    
    if (verbose) {
      Rcout << "Maximum delta for Q_f_star: " << md_Q_f_star << '\n';
      Rcout << "Maximum delta for r_f_star: " << md_r_f_star << '\n';
      Rcout << "Maximum delta for Q_s_1: " << md_Q_s_1 << '\n';
      Rcout << "Maximum delta for r_s_1: " << md_r_s_1 << '\n';
      Rcout << "Maximum delta for Psi_dot: " << md_Psi_dot << '\n';
      Rcout << "Maximum delta for nu_dot: " << md_nu_dot << '\n';
    }
    
    if (thresh_1*bmd_Q_f_star > md_Q_f_star && thresh_1*bmd_r_f_star > md_r_f_star && thresh_1*bmd_Q_s_1 > md_Q_s_1 && thresh_1*bmd_r_s_1 > md_r_s_1 && thresh_2*bmd_Psi_dot > md_Psi_dot && thresh_2*bmd_nu_dot > md_nu_dot && pass >= min_passes - 1) {
      if (verbose) {
        Rcout << "EP has converged; stopping EP\n";
      }
      
      break;
    }
  }
  
  // Return mean parameters
  return List::create(_["mu_dot"] = mu_dot, _["Sigma_dot"] = Sigma_dot, _["nu_dot"] = nu_dot, _["Psi_dot"] = Psi_dot);
}

// [[Rcpp::export]]
List ep_ns_get_marginals(int N, int P, int L, int Q, vec mu_dot, mat Sigma_dot) {
  // Expectation propagation for mixed-effects binomial regression (non-sparse)
  // Compute one-dimensional marginals from EP approximation for theta
  vec Sigma = Sigma_dot.diag();
  return List::create(_["mu"] = mu_dot, _["Sigma"] = Sigma);
}

// [[Rcpp::export]]
mat ep_ns_get_samples(int N, int P, int L, int Q, vec mu_dot, mat Sigma_dot, double nu_dot, mat Psi_dot, int M) {
  // Expectation propagation for mixed-effects binomial regression (non-sparse)
  // Generate samples from EP approximation
  
  // Samples for theta
  mat L_Sigma_dot = chol(Sigma_dot, "lower");
  mat theta_samples = zeros(M, L*Q + P);
  
  for (int m = 0; m < M; ++m) {
    vec z = zeros(L*Q + P);
    
    for (int i = 0; i < L*Q + P; ++i) {
      z(i) = rnorm(0.0, 1.0);
    }
    
    theta_samples.row(m) = (mu_dot + L_Sigma_dot*z).t();
  }
  
  // Samples for Sigma
  Environment env("package:CholWishart");
  Function rInvWishart_r = env["rInvWishart"];
  
  mat Sigma_samples = zeros(M, Q*(Q + 1)/2);
  
  for (int m = 0; m < M; ++m) {
    NumericVector Sigma_vec = rInvWishart_r(_["n"] = 1, _["df"] = nu_dot, _["S"] = Psi_dot);
    mat Sigma_mat = zeros(Q, Q);
    
    for (int i = 0; i < Q; ++i) {
      for (int j = 0; j < Q; ++j) {
        Sigma_mat(i, j) = Sigma_vec(i + Q*j);
      }
    }
    
    Sigma_samples.row(m) = vech_upper(Sigma_mat, Q).t();
  }
  
  return join_rows(theta_samples, Sigma_samples);
}
