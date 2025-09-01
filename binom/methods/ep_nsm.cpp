
// Expectation propagation for mixed-effects binomial regression (non-sparse, MCMC)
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

// [[Rcpp::export]]
List h_mom_f(double y, double aleph, double mu, double Sigma, double eta, int n_grid, double mult) {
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
  
  return List::create(_["mu_h"] = mu_h, _["Sigma_h"] = Sigma_h);
}
