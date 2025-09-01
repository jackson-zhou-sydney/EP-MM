//
// Stan model for tilted distributions for random-effects sites
//
functions {
  real softplus(real x) {
    return x > 20 ? x : log1p_exp(-abs(x)) + fmax(x, 0);
  }

  matrix softplus_diag(matrix L_in) {
    matrix[rows(L_in), cols(L_in)] L = L_in;
    int n = rows(L);
    for (i in 1:n) {
      L[i, i] = softplus(L[i, i]);
    }
    return L;
  }

  matrix vech_inv(vector xi, int Q) {
    matrix[Q, Q] L = rep_matrix(0, Q, Q);
    int idx = 1;
    for (j in 1:Q) {
      for (i in j:Q) {
        L[i, j] = xi[idx];
        idx += 1;
      }
    }
    return L;
  }
}

data {
  int<lower=1> Q;
  vector[Q + (Q * (Q + 1)) / 2] mu;
  cov_matrix[Q + (Q * (Q + 1)) / 2] Sigma;
  real<lower=0> eta;
}

parameters {
  vector[Q + (Q * (Q + 1)) / 2] alpha;
}

model {
  int xi_len = (Q * (Q + 1)) / 2;
  vector[Q] u = segment(alpha, 1, Q);
  vector[xi_len] xi = segment(alpha, Q + 1, xi_len);

  matrix[Q, Q] L_xi = vech_inv(xi, Q);
  L_xi = softplus_diag(L_xi);
  matrix[Q, Q] Sigma_xi = L_xi * L_xi';
  
  target += eta * multi_normal_lpdf(u | rep_vector(0, Q), Sigma_xi);
  target += multi_normal_lpdf(alpha | mu, Sigma);
}
