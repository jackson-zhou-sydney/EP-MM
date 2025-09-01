
// Distributed expectation propagation for mixed-effects binomial regression (central node modules)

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

// [[Rcpp::export]]
List beta_natural(vec mu_beta, mat Sigma_beta) {
  // Calculate natural parameters for the prior distribution of beta
  mat Q_beta = symmatu(inv_sympd(Sigma_beta));
  vec r_beta = Q_beta*mu_beta;
  
  return List::create(_["r_beta"] = r_beta, _["Q_beta"] = Q_beta);
}

// [[Rcpp::export]]
List aux_stat(mat B_22, mat B_12_bar) {
  // Calculate auxiliary statistics of theta approximation
  mat S = B_22 - B_12_bar;
  mat S_inv = symmatu(inv(S));
  
  return List::create(_["S"] = S, _["S_inv"] = S_inv);
}

// [[Rcpp::export]]
List cavity(int L, int Q, double nu_Sigma, mat Psi_Sigma, double nu_dot, mat Psi_dot) {
  // Calculate cavity distribution in Sigma
  mat Psi_cav = Psi_dot - (Psi_dot - Psi_Sigma)/L;
  double nu_cav = nu_dot - ((nu_dot - nu_Sigma)/L - (Q + 1)) - (Q + 1);
  
  return List::create(_["nu_cav"] = nu_cav, _["Psi_cav"] = Psi_cav);
}

// [[Rcpp::export]]
List init_Sigma(int L, int Q, double nu_Sigma, mat Psi_Sigma, double nu_s_2, mat Psi_s_2) {
  // Initialise Sigma component of site approximations
  mat Psi_dot = Psi_Sigma + L*Psi_s_2;
  double nu_dot = nu_Sigma + L*nu_s_2 + L*(Q + 1);
  
  return List::create(_["nu_dot"] = nu_dot, _["Psi_dot"] = Psi_dot);
}

// [[Rcpp::export]]
List refine_Sigma(int P, int L, int Q, 
                  double nu_Sigma, mat Psi_Sigma, 
                  arma::cube B_11, vec d_1, vec d_2, mat B_12_til, vec d_1_til, mat S_inv, double nu_dot, mat Psi_dot) {
  // Refine Sigma component of site approximations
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
  
  double md_Psi_dot = norm(Psi_dot_dif, "fro");
  double md_nu_dot = abs(nu_dot_dif);
  
  return List::create(_["nu_dot_new"] = nu_dot_new, _["Psi_dot_new"] = Psi_dot_new,
                      _["md_nu_dot"] = md_nu_dot, _["md_Psi_dot"] = md_Psi_dot);
}
