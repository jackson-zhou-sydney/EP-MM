
// Expectation propagation for mixed-effects ZIP regression
// C++ component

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

double log_sum_exp(vec x) {
  // LogSumExp function (vector)
  double x_max = x.max();
  return log(sum(exp(x - x_max))) + x_max;
}

double log_sum_exp(mat x) {
  // LogSumExp function (matrix)
  double x_max = x.max();
  return log(accu(exp(x - x_max))) + x_max;
}

double trap_unif_2d(double delta_x_0, double delta_x_1, mat y) {
  // Uniform trapezoidal integration (2D)
  y.row(0) = 0.5*y.row(0);
  y.col(0) = 0.5*y.col(0);
  y.row(y.n_rows - 1) = 0.5*y.row(y.n_rows - 1);
  y.col(y.n_cols - 1) = 0.5*y.col(y.n_cols - 1);
  return delta_x_0*delta_x_1*accu(y);
}

double log_trap_unif_2d(double log_delta_x_0, double log_delta_x_1, mat log_y) {
  // Uniform trapezoidal integration on log scale (2D)
  log_y.row(0) = log_y.row(0) - log(2);
  log_y.col(0) = log_y.col(0) - log(2);
  log_y.row(log_y.n_rows - 1) = log_y.row(log_y.n_rows - 1) - log(2);
  log_y.col(log_y.n_cols - 1) = log_y.col(log_y.n_cols - 1) - log(2);
  return log_delta_x_0 + log_delta_x_1 + log_sum_exp(log_y);
}

double log_h_f(vec x, double y, double o, vec mu, mat Q, double eta) {
  // Unnormalised log tilted distribution for likelihood sites
  vec x_mu = x - mu;
  if (y == 0) {
    vec log_sum_exp_arg = { plogis(x(1), 0.0, 1.0, 1, 1), plogis(-x(1), 0.0, 1.0, 1, 1) - exp(x(0) + o) };
    return eta*log_sum_exp(log_sum_exp_arg) - 0.5*dot(x_mu, Q*x_mu);
  } else {
    return eta*(plogis(-x(1), 0.0, 1.0, 1, 1) + y*(x(0) + o) - exp(x(0) + o) - lgamma(y + 1)) - 0.5*dot(x_mu, Q*x_mu);
  }
}

vec log_h_f_grad(vec x, double y, double o, vec mu, mat Q, double eta) {
  // Unnormalised log tilted distribution for likelihood sites (gradient)
  vec grad = zeros(2);
  double plogis_x_1 = plogis(x(1), 0.0, 1.0, 1, 0);
  double plogis_nx_1 = 1 - plogis_x_1;
  double exo = exp(x(0) + o);
  
  if (y == 0) {
    grad(0) = (-exo*eta*plogis_nx_1)/(plogis_nx_1 + exp(exo)*plogis_x_1);
    grad(1) = (eta*(-plogis_nx_1 + pow(plogis_nx_1, 2) - exp(exo)*(-1 + plogis_x_1)*plogis_x_1))/(plogis_nx_1 + exp(exo)*plogis_x_1);
  } else {
    grad(0) = eta*(-exo + y);
    grad(1) = eta*(-1 + plogis_nx_1);
  }
  
  grad += -Q*(x - mu);
  return grad;
}

mat log_h_f_hess(vec x, double y, double o, vec mu, mat Q, double eta) {
  // Unnormalised log tilted distribution for likelihood sites (Hessian)
  mat hess = zeros(2, 2);
  double plogis_x_1 = plogis(x(1), 0.0, 1.0, 1, 0);
  double plogis_nx_1 = 1 - plogis_x_1;
  double exo = exp(x(0) + o);
  
  if (y == 0) {
    hess(0, 0) = exo*eta*plogis_nx_1*(-plogis_nx_1 + exp(exo)*(-1 + exo)*plogis_x_1)/pow(plogis_nx_1 + exp(exo)*plogis_x_1, 2);
    hess(0, 1) = -(exp(exo)*exo*eta*plogis_nx_1*plogis_x_1*(-2 + plogis_nx_1 + plogis_x_1))/pow(plogis_nx_1 + exp(exo)*plogis_x_1, 2);
    hess(1, 0) = hess(0, 1);
    hess(1, 1) = (eta*(pow(plogis_nx_1, 4) + exp(2*exo)*(-1 + plogis_x_1)*pow(plogis_x_1, 3) + exp(exo)*pow(plogis_nx_1, 2)*plogis_x_1*(-5 + 2*plogis_x_1) + pow(plogis_nx_1, 3)*(-1 + 2*exp(exo)*plogis_x_1) + exp(exo)*plogis_nx_1*plogis_x_1*(4 - 5*plogis_x_1 + 2*pow(plogis_x_1, 2))))/pow(plogis_nx_1 + exp(exo)*plogis_x_1, 2);
  } else {
    hess(0, 0) = -exo*eta;
    hess(0, 1) = 0;
    hess(1, 0) = hess(0, 1);
    hess(1, 1) = -eta*(1 - plogis_nx_1)*plogis_nx_1;
  }
  
  hess += -Q;
  return hess;
}

class LogHFObjective: public MFuncGrad {
private:
  double y;
  double o;
  vec mu;
  mat Q;
  double eta;
public:
  LogHFObjective(double y_, double o_, vec mu_, mat Q_, double eta_) : y(y_), o(o_), mu(mu_), Q(Q_), eta(eta_) {}
  
  double f_grad(Constvec& x, Refvec grad) {
    vec x_arma = { x(0), x(1) };
    double f = -log_h_f(x_arma, y, o, mu, Q, eta);
    vec grad_arma = -log_h_f_grad(x_arma, y, o, mu, Q, eta);
    grad(0) = grad_arma(0);
    grad(1) = grad_arma(1);
    return f;
  }
};

// [[Rcpp::export]]
List h_mom_f(double y, double o, vec mu, mat Sigma, double eta, int n_grid, double mult) {
  // Unnormalised tilted distribution moments for likelihood sites
  mat Q = { {Sigma(1, 1), -Sigma(0, 1)}, 
  {-Sigma(1, 0), Sigma(0, 0)} };
  
  Q = Q/(Sigma(0, 0)*Sigma(1, 1) - Sigma(0, 1)*Sigma(1, 0));
  
  LogHFObjective log_h_f_objective(y, o, mu, Q, eta);
  
  VectorXd x_est = VectorXd::Zero(2);
  x_est(0) = mu(0);
  x_est(1) = mu(1);
  double fopt;
  int status = optim_lbfgs(log_h_f_objective, x_est, fopt, 1000);
  if (status < 0) {
    stop("Failed to converge");
  }
  
  vec l_mu = { x_est(0), x_est(1) };
  mat l_Q = -log_h_f_hess(l_mu, y, o, mu, Q, eta);
  mat l_Sigma = { {l_Q(1, 1), -l_Q(0, 1)}, 
  {-l_Q(1, 0), l_Q(0, 0)} };
  
  l_Sigma = l_Sigma/(l_Q(0, 0)*l_Q(1, 1) - l_Q(0, 1)*l_Q(1, 0));
  
  vec x_0_vals = linspace(l_mu(0) - mult*sqrt(l_Sigma(0, 0)), l_mu(0) + mult*sqrt(l_Sigma(0, 0)), n_grid);
  vec x_1_vals = linspace(l_mu(1) - mult*sqrt(l_Sigma(1, 1)), l_mu(1) + mult*sqrt(l_Sigma(1, 1)), n_grid);
  mat log_y_0_vals = zeros(n_grid, n_grid);
  
  for (int i = 0; i < n_grid; ++i) {
    for (int j = 0; j < n_grid; ++j) {
      vec x = { x_0_vals(i), x_1_vals(j) };
      log_y_0_vals(i, j) = log_h_f(x, y, o, mu, Q, eta);
    }
  }
  
  double log_i_h_0 = log_trap_unif_2d(log(x_0_vals(1) - x_0_vals(0)), log(x_1_vals(1) - x_1_vals(0)), log_y_0_vals);
  
  mat y_0_vals_norm = zeros(n_grid, n_grid);
  mat y_1_1_vals_norm = zeros(n_grid, n_grid);
  mat y_1_2_vals_norm = zeros(n_grid, n_grid);
  mat y_2_11_vals_norm = zeros(n_grid, n_grid);
  mat y_2_12_vals_norm = zeros(n_grid, n_grid);
  mat y_2_22_vals_norm = zeros(n_grid, n_grid);
  
  for (int i = 0; i < n_grid; ++i) {
    for (int j = 0; j < n_grid; ++j) {
      y_0_vals_norm(i, j) = exp(log_y_0_vals(i, j) - log_i_h_0);
      y_1_1_vals_norm(i, j) = x_0_vals(i)*y_0_vals_norm(i, j);
      y_1_2_vals_norm(i, j) = x_1_vals(j)*y_0_vals_norm(i, j);
      y_2_11_vals_norm(i, j) = x_0_vals(i)*y_1_1_vals_norm(i, j);
      y_2_12_vals_norm(i, j) = x_1_vals(j)*y_1_1_vals_norm(i, j);
      y_2_22_vals_norm(i, j) = x_1_vals(j)*y_1_2_vals_norm(i, j);
    }
  }
  
  double i_1_1 = trap_unif_2d(x_0_vals(1) - x_0_vals(0), x_1_vals(1) - x_1_vals(0), y_1_1_vals_norm);
  double i_1_2 = trap_unif_2d(x_0_vals(1) - x_0_vals(0), x_1_vals(1) - x_1_vals(0), y_1_2_vals_norm);
  
  double i_2_11 = trap_unif_2d(x_0_vals(1) - x_0_vals(0), x_1_vals(1) - x_1_vals(0), y_2_11_vals_norm);
  double i_2_12 = trap_unif_2d(x_0_vals(1) - x_0_vals(0), x_1_vals(1) - x_1_vals(0), y_2_12_vals_norm);
  double i_2_22 = trap_unif_2d(x_0_vals(1) - x_0_vals(0), x_1_vals(1) - x_1_vals(0), y_2_22_vals_norm);
  
  vec mu_h = { i_1_1, i_1_2 };
  
  mat i_h_2 = { {i_2_11, i_2_12}, 
  {i_2_12, i_2_22} };
  
  mat Sigma_h = i_h_2 - mu_h*mu_h.t();
  
  return List::create(_["mu_h"] = mu_h, _["Sigma_h"] = Sigma_h);
}
