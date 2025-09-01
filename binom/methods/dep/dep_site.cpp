
// Distributed expectation propagation for mixed-effects binomial regression (site node modules)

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
List init_theta(int N_proc, int P, int L, int L_proc, vec L_split_vals, int Q, mat X_proc, mat Z_tilde_proc, vec ll_proc,
                double r_f_star, double Q_f_star, vec r_s_1, mat Q_s_1) {
  // Initialise theta component of site approximations
  vec Q_f_star_vals_proc = zeros(N_proc);
  vec r_f_star_vals_proc = zeros(N_proc);
  
  arma::cube Q_s_1_vals_proc = zeros(Q, Q, L_proc);
  mat r_s_1_vals_proc = zeros(Q, L_proc);
  
  arma::cube B_11_proc = zeros(Q, Q, L);
  mat B_12_proc = zeros(L*Q, P);
  mat B_22_proc = zeros(P, P);
  vec d_1_proc = zeros(L*Q);
  vec d_2_proc = zeros(P);
  
  for (int k_proc = 0; k_proc < N_proc + L_proc; ++k_proc) {
    if (k_proc < N_proc) {
      // Likelihood sites
      int n_proc = k_proc;
      int l = int(ll_proc(n_proc));
      
      Q_f_star_vals_proc(n_proc) = Q_f_star;
      r_f_star_vals_proc(n_proc) = r_f_star;
      
      vec A = zeros(Q + P);
      A.subvec(0, Q - 1) = Z_tilde_proc.row(n_proc).t();
      A.subvec(Q, Q + P - 1) = X_proc.row(n_proc).t();
      
      mat AQAT = Q_f_star*A*A.t();
      vec Ar = r_f_star*A;
      
      B_11_proc.slice(l) += AQAT.submat(0, 0, Q - 1, Q - 1);
      B_12_proc.submat(l*Q, 0, (l + 1)*Q - 1, P - 1) += AQAT.submat(0, Q, Q - 1, Q + P - 1);
      B_22_proc += AQAT.submat(Q, Q, Q + P - 1, Q + P - 1);
      d_1_proc.subvec(l*Q, (l + 1)*Q - 1) += Ar.subvec(0, Q - 1);
      d_2_proc += Ar.subvec(Q, Q + P - 1);
    } else {
      // Random-effects sites (u component)
      int l_proc = k_proc - N_proc;
      int l = int(L_split_vals(l_proc));
      
      Q_s_1_vals_proc.slice(l_proc) = Q_s_1;
      r_s_1_vals_proc.col(l_proc) = r_s_1;
      
      B_11_proc.slice(l) += Q_s_1;
      d_1_proc.subvec(l*Q, (l + 1)*Q - 1) += r_s_1;
    }
  }
  
  // Precompute auxiliary statistics
  mat B_12_til_proc = zeros(L*Q, P);
  vec d_1_til_proc = zeros(P);
  mat B_12_bar_proc = zeros(P, P);
  
  for (int l_proc = 0; l_proc < L_proc; ++l_proc) {
    int l = int(L_split_vals(l_proc));
    B_12_til_proc.submat(l*Q, 0, (l + 1)*Q - 1, P - 1) = symmatu(inv_sympd(B_11_proc.slice(l)))*B_12_proc.submat(l*Q, 0, (l + 1)*Q - 1, P - 1);
    d_1_til_proc += B_12_til_proc.submat(l*Q, 0, (l + 1)*Q - 1, P - 1).t()*d_1_proc.subvec(l*Q, (l + 1)*Q - 1);
    B_12_bar_proc += B_12_proc.submat(l*Q, 0, (l + 1)*Q - 1, P - 1).t()*B_12_til_proc.submat(l*Q, 0, (l + 1)*Q - 1, P - 1);
  }

  return List::create(_["B_11_proc"] = B_11_proc, _["B_12_proc"] = B_12_proc, _["B_22_proc"] = B_22_proc, _["d_1_proc"] = d_1_proc, _["d_2_proc"] = d_2_proc,
                      _["B_12_til_proc"] = B_12_til_proc, _["d_1_til_proc"] = d_1_til_proc, _["B_12_bar_proc"] = B_12_bar_proc,
                      _["r_f_star_vals_proc"] = r_f_star_vals_proc, _["Q_f_star_vals_proc"] = Q_f_star_vals_proc, _["r_s_1_vals_proc"] = r_s_1_vals_proc, _["Q_s_1_vals_proc"] = Q_s_1_vals_proc);
}

// [[Rcpp::export]]
List refine_theta(int N_proc, int P, int L, int L_proc, vec L_split_vals, int Q, vec y_proc, vec aleph_proc, mat X_proc, mat Z_tilde_proc, vec ll_proc,
                  vec r_f_star_vals_proc, vec Q_f_star_vals_proc, mat r_s_1_vals_proc, arma::cube Q_s_1_vals_proc,
                  arma::cube B_11, vec d_1, vec d_2, mat B_12_til, vec d_1_til, mat S_inv, double nu_cav, mat Psi_cav,
                  double eta, double zeta, int n_grid, double mult) {
  // Refine theta component of site approximations
  vec deltas_Q_f_star_proc = zeros(N_proc);
  vec deltas_r_f_star_proc = zeros(N_proc);
  vec deltas_Q_s_1_proc = zeros(L_proc);
  vec deltas_r_s_1_proc = zeros(L_proc);
  
  arma::cube B_11_proc = zeros(Q, Q, L);
  mat B_12_proc = zeros(L*Q, P);
  mat B_22_proc = zeros(P, P);
  vec d_1_proc = zeros(L*Q);
  vec d_2_proc = zeros(P);
  
  for (int k_proc = 0; k_proc < N_proc + L_proc; ++k_proc) {
    if (k_proc < N_proc) {
      // Likelihood sites
      int n_proc = k_proc;
      int l = int(ll_proc(n_proc));
      
      vec A = zeros(Q + P);
      A.subvec(0, Q - 1) = Z_tilde_proc.row(n_proc).t();
      A.subvec(Q, Q + P - 1) = X_proc.row(n_proc).t();
      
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
      
      double Q_cav_star = Q_dot_star - eta*Q_f_star_vals_proc(n_proc);
      double r_cav_star = r_dot_star - eta*r_f_star_vals_proc(n_proc);
      
      if (Q_cav_star <= 0) {
        mat AQAT = Q_f_star_vals_proc(n_proc)*A*A.t();
        vec Ar = r_f_star_vals_proc(n_proc)*A;
        
        B_11_proc.slice(l) += AQAT.submat(0, 0, Q - 1, Q - 1);
        B_12_proc.submat(l*Q, 0, (l + 1)*Q - 1, P - 1) += AQAT.submat(0, Q, Q - 1, Q + P - 1);
        B_22_proc += AQAT.submat(Q, Q, Q + P - 1, Q + P - 1);
        d_1_proc.subvec(l*Q, (l + 1)*Q - 1) += Ar.subvec(0, Q - 1);
        d_2_proc += Ar.subvec(Q, Q + P - 1);
        
        continue;
      }
      
      double Sigma_cav_star = 1/Q_cav_star;
      double mu_cav_star = Sigma_cav_star*r_cav_star;
      
      tuple <double, double> h_mom_f_res = h_mom_f(y_proc(n_proc), aleph_proc(n_proc), mu_cav_star, Sigma_cav_star, eta, n_grid, mult);
      double Sigma_h_star = get<1>(h_mom_f_res);
      double mu_h_star = get<0>(h_mom_f_res);
      
      double Q_h_star = 1/Sigma_h_star;
      double r_h_star = Q_h_star*mu_h_star;
      
      double Q_new_star = (1 - zeta)*Q_f_star_vals_proc(n_proc) + (zeta/eta)*(Q_h_star - Q_cav_star);
      double r_new_star = (1 - zeta)*r_f_star_vals_proc(n_proc) + (zeta/eta)*(r_h_star - r_cav_star);
      
      double Q_dif_star = Q_new_star - Q_f_star_vals_proc(n_proc);
      double r_dif_star = r_new_star - r_f_star_vals_proc(n_proc);
      
      deltas_Q_f_star_proc(n_proc) = abs(Q_dif_star);
      deltas_r_f_star_proc(n_proc) = abs(r_dif_star);
      
      Q_f_star_vals_proc(n_proc) = Q_new_star;
      r_f_star_vals_proc(n_proc) = r_new_star;
      
      mat AQAT = Q_new_star*A*A.t();
      vec Ar = r_new_star*A;
      
      B_11_proc.slice(l) += AQAT.submat(0, 0, Q - 1, Q - 1);
      B_12_proc.submat(l*Q, 0, (l + 1)*Q - 1, P - 1) += AQAT.submat(0, Q, Q - 1, Q + P - 1);
      B_22_proc += AQAT.submat(Q, Q, Q + P - 1, Q + P - 1);
      d_1_proc.subvec(l*Q, (l + 1)*Q - 1) += Ar.subvec(0, Q - 1);
      d_2_proc += Ar.subvec(Q, Q + P - 1);
    } else {
      // Random-effects sites (u component)
      int l_proc = k_proc - N_proc;
      int l = int(L_split_vals(l_proc));
      
      mat Sigma_dot_u = symmatu(inv_sympd(B_11.slice(l))) + B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1)*S_inv*B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1).t();
      vec mu_dot_u = symmatu(inv_sympd(B_11.slice(l)))*d_1.subvec(l*Q, (l + 1)*Q - 1) - B_12_til.submat(l*Q, 0, (l + 1)*Q - 1, P - 1)*S_inv*(d_2 - d_1_til);
      
      mat Q_dot_u = symmatu(inv_sympd(Sigma_dot_u));
      vec r_dot_u = Q_dot_u*mu_dot_u;
      
      mat Q_cav = Q_dot_u + (2/(nu_cav + 1))*Q_s_1_vals_proc.slice(l_proc);
      vec r_cav = r_dot_u + (2/(nu_cav + 1))*r_s_1_vals_proc.col(l_proc);
      
      vec Q_cav_eigenvals = eig_sym(Q_cav);
      vec Psi_cav_eigenvals = eig_sym(Psi_cav);
      
      if (min(Q_cav_eigenvals) <= 0 || min(Psi_cav_eigenvals) <= 0 || nu_cav <= Q - 1) {
        B_11_proc.slice(l) += Q_s_1_vals_proc.slice(l_proc);
        d_1_proc.subvec(l*Q, (l + 1)*Q - 1) += r_s_1_vals_proc.col(l_proc);
        
        continue;
      }
      
      mat Sigma_cav = symmatu(inv_sympd(Q_cav));
      vec mu_cav = Sigma_cav*r_cav;
      
      tuple <vec, mat> h_mom_s_1_res = h_mom_s_1(mu_cav, Sigma_cav, Psi_cav);
      mat Sigma_h = get<1>(h_mom_s_1_res);
      vec mu_h = get<0>(h_mom_s_1_res);
      
      mat Q_h = symmatu(inv_sympd(Sigma_h));
      vec r_h = Q_h*mu_h;
      
      mat Q_new = (1 - zeta)*Q_s_1_vals_proc.slice(l_proc) - 0.5*zeta*(nu_cav + 1)*(Q_h - Q_cav);
      vec r_new = (1 - zeta)*r_s_1_vals_proc.col(l_proc) - 0.5*zeta*(nu_cav + 1)*(r_h - r_cav);
      
      mat Q_dif = Q_new - Q_s_1_vals_proc.slice(l_proc);
      vec r_dif = r_new - r_s_1_vals_proc.col(l_proc);
      
      deltas_Q_s_1_proc(l_proc) = norm(Q_dif, "fro");
      deltas_r_s_1_proc(l_proc) = norm(r_dif, 2);
      
      Q_s_1_vals_proc.slice(l_proc) = Q_new;
      r_s_1_vals_proc.col(l_proc) = r_new;
      
      B_11_proc.slice(l) += Q_new;
      d_1_proc.subvec(l*Q, (l + 1)*Q - 1) += r_new;
    }
  }
  
  // Precompute auxiliary statistics
  mat B_12_til_proc = zeros(L*Q, P);
  vec d_1_til_proc = zeros(P);
  mat B_12_bar_proc = zeros(P, P);
  
  for (int l_proc = 0; l_proc < L_proc; ++l_proc) {
    int l = int(L_split_vals(l_proc));
    B_12_til_proc.submat(l*Q, 0, (l + 1)*Q - 1, P - 1) = symmatu(inv_sympd(B_11_proc.slice(l)))*B_12_proc.submat(l*Q, 0, (l + 1)*Q - 1, P - 1);
    d_1_til_proc += B_12_til_proc.submat(l*Q, 0, (l + 1)*Q - 1, P - 1).t()*d_1_proc.subvec(l*Q, (l + 1)*Q - 1);
    B_12_bar_proc += B_12_proc.submat(l*Q, 0, (l + 1)*Q - 1, P - 1).t()*B_12_til_proc.submat(l*Q, 0, (l + 1)*Q - 1, P - 1);
  }

  return List::create(_["B_11_proc"] = B_11_proc, _["B_12_proc"] = B_12_proc, _["B_22_proc"] = B_22_proc, _["d_1_proc"] = d_1_proc, _["d_2_proc"] = d_2_proc,
                      _["B_12_til_proc"] = B_12_til_proc, _["d_1_til_proc"] = d_1_til_proc, _["B_12_bar_proc"] = B_12_bar_proc,
                      _["r_f_star_vals_proc"] = r_f_star_vals_proc, _["Q_f_star_vals_proc"] = Q_f_star_vals_proc, _["r_s_1_vals_proc"] = r_s_1_vals_proc, _["Q_s_1_vals_proc"] = Q_s_1_vals_proc,
                      _["md_r_f_star_proc"] = max(deltas_r_f_star_proc), _["md_Q_f_star_proc"] = max(deltas_Q_f_star_proc), _["md_r_s_1_proc"] = max(deltas_r_s_1_proc), _["md_Q_s_1_proc"] = max(deltas_Q_s_1_proc));
}
