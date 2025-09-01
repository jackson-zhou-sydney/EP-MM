
# Gaussian variational Bayes for mixed-effects binomial regression

mode = ARGS[1]

using CSV
using Distributions
using Calculus

function vech(A::Array{Float64,2}, n::Int64)
  size_x = Int64(0.5*n*(n + 1))
  x = zeros(size_x)
  for i in 1:n
    x[Int64(size_x - 0.5*i*(i + 1) + 1):Int64(size_x - 0.5*(i - 1)*i)] = A[(n - i + 1):n, n - i + 1]
  end
  return(x)
end

function vech_inv(x::Array{Float64,1}, n::Int64)
  size_x = size(x, 1)
  A = zeros(n, n)
  for i in 1:n
    A[(n - i + 1):n, n - i + 1] = x[Int64(size_x - 0.5*i*(i + 1) + 1):Int64(size_x - 0.5*(i - 1)*i)]
  end
  return(A)
end

function vech_ind(k::Int64, n::Int64)
  x = n
  j = 1
  
  while true
    if k > x
      k = k - x
      x = x - 1
      j = j + 1
    else
      i = k + j - 1
      return([i; j])
    end
  end
end

function logh(theta::Vector, N::Int64, P::Int64, L::Int64, Q::Int64, y::Array{Float64,1}, aleph::Array{Float64,1}, X::Array{Float64,2}, Z_tilde::Array{Float64,2}, ll::Array{Int64,1},
              nu_Sigma::Float64, Psi_Sigma::Array{Float64,2}, mu_beta::Array{Float64,1}, Sigma_beta::Array{Float64,2})
    u = theta[1:(L*Q)]
    L_tilde_vech = theta[(L*Q + 1):Int64(L*Q + 0.5*Q*(Q + 1))]
    beta = theta[Int64(L*Q + 0.5*Q*(Q + 1) + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P)]
    
    L_tilde = vech_inv(L_tilde_vech, Q)
    L_mat = L_tilde
    L_mat[diagind(L_mat)] = exp(L_mat[diagind(L_mat)])
    Sigma = L_mat*L_mat'
    
    total = 0
    
    for n in 1:N
      Z_tilde_u_X_beta = vecdot(Z_tilde[n, :], u[((ll[n] - 1)*Q + 1):(ll[n]*Q)]) + vecdot(X[n, :], beta)
      total += y[n]*logcdf(Normal(), Z_tilde_u_X_beta) + (aleph[n] - y[n])*logcdf(Normal(), -Z_tilde_u_X_beta)
    end
    
    for l in 1:L
      total += logpdf(MvNormal(zeros(Q), Sigma), u[((l - 1)*Q + 1):(l*Q)])
    end
    
    total += logpdf(InverseWishart(nu_Sigma, Psi_Sigma), Sigma)
    total += logpdf(MvNormal(mu_beta, Sigma_beta), beta)
    
    return(total)
end

function gradlogh(theta::Vector, N::Int64, P::Int64, L::Int64, Q::Int64, y::Array{Float64,1}, aleph::Array{Float64,1}, X::Array{Float64,2}, Z_tilde::Array{Float64,2}, ll::Array{Int64,1},
                  nu_Sigma::Float64, Psi_Sigma::Array{Float64,2}, mu_beta::Array{Float64,1}, Sigma_beta::Array{Float64,2})
    u = theta[1:(L*Q)]
    L_tilde_vech = theta[(L*Q + 1):Int64(L*Q + 0.5*Q*(Q + 1))]
    beta = theta[Int64(L*Q + 0.5*Q*(Q + 1) + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P)]
    
    L_tilde = vech_inv(L_tilde_vech, Q)
    L_mat = L_tilde
    L_mat[diagind(L_mat)] = exp(L_mat[diagind(L_mat)])
    Sigma = L_mat*L_mat'
    Sigma_inv = inv(Sigma)
    
    Z_tilde_u_X_beta = zeros(N)
    for n in 1:N
        Z_tilde_u_X_beta[n] = vecdot(Z_tilde[n, :], u[((ll[n] - 1)*Q + 1):(ll[n]*Q)]) + vecdot(X[n, :], beta)
    end
    
    zeta_terms = y.*exp(logpdf(Normal(), Z_tilde_u_X_beta) - logcdf(Normal(), Z_tilde_u_X_beta)) - (aleph - y).*exp(logpdf(Normal(), -Z_tilde_u_X_beta) - logcdf(Normal(), -Z_tilde_u_X_beta))
    
    grad = zeros(Int64(L*Q + 0.5*Q*(Q + 1) + P))
    
    zeta_Z_tilde = zeros(N, Q)
    for n in 1:N
      zeta_Z_tilde[n, :] = zeta_terms[n]*Z_tilde[n, :]
    end
    
    for l in 1:L
        grad[((l - 1)*Q + 1):(l*Q)] = sum(zeta_Z_tilde[ll .== l, :], 1)' - Sigma\u[((l - 1)*Q + 1):(l*Q)]
    end
    
    for k in 1:Int64(0.5*Q*(Q + 1))
        dSigma_dl = zeros(Q, Q)
        vech_ind_res = vech_ind(k, Q)
        m = vech_ind_res[1]
        n = vech_ind_res[2]
        
        if m == n
            dSigma_dl[:, m] = exp(L_tilde_vech[k])*L_mat[:, n]
            dSigma_dl[m, :] = dSigma_dl[:, m]'
            dSigma_dl[m, m] = 2*exp(2*L_tilde_vech[k])
        else
            dSigma_dl[:, m] = L_mat[:, n]
            dSigma_dl[m, :] = dSigma_dl[:, m]'
            dSigma_dl[m, m] = 2*L_tilde_vech[k]
        end
        
        grad[L*Q + k] -= 0.5*(L + nu_Sigma + Q + 1)*trace(Sigma_inv*dSigma_dl)
        
        grad[L*Q + k] += 0.5*trace(Sigma_inv*Psi_Sigma*Sigma_inv*dSigma_dl)
        
        for l in 1:L
            grad[L*Q + k] += 0.5*trace((Sigma_inv*u[((l - 1)*Q + 1):(l*Q)]*u[((l - 1)*Q + 1):(l*Q)]'*Sigma_inv)*dSigma_dl)
        end
    end
    
    for p in 1:P
        grad[Int64(L*Q + 0.5*Q*(Q + 1) + p)] = sum(zeta_terms.*X[:, p])
    end
    grad[Int64(L*Q + 0.5*Q*(Q + 1) + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P)] -= Sigma_beta\(beta - mu_beta)
    
    return(grad)
end

function gvb(N::Int64, P::Int64, L::Int64, Q::Int64, y::Array{Float64,1}, aleph::Array{Float64,1}, X::Array{Float64,2}, Z_tilde::Array{Float64,2}, ll::Array{Int64,1},
             nu_Sigma::Float64, Psi_Sigma::Array{Float64,2}, mu_beta::Array{Float64,1}, Sigma_beta::Array{Float64,2},
             N_iter::Int64, rho::Float64, F::Int64, tol::Int64)
    # Gaussian variational Bayes for mixed-effects binomial regression
    d = Int64(L*Q + 0.5*Q*(Q + 1) + P)
    nz = Int64(L*Q^2 + (0.5*Q*(Q + 1) + P)*L*Q + 0.5*(0.5*Q*(Q + 1) + P)*(0.5*Q*(Q + 1) + P + 1))
    I = Array(Int64, nz)
    J = Array(Int64, nz)
    
    for l in 1:L
      I[((l - 1)*Q^2 + 1):(l*Q^2)] = (l - 1)*Q + repeat(1:Q, outer = Q)
      J[((l - 1)*Q^2 + 1):(l*Q^2)] = (l - 1)*Q + repeat(1:Q, inner = Q)
    end
    
    I[(L*Q^2 + 1):Int64(L*Q^2 + (0.5*Q*(Q + 1) + P)*L*Q)] = repeat((L*Q + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P), outer = L*Q)
    J[(L*Q^2 + 1):Int64(L*Q^2 + (0.5*Q*(Q + 1) + P)*L*Q)] = repeat(1:(L*Q), inner = Int64(0.5*Q*(Q + 1) + P))
    
    lindex = Int64(L*Q^2 + (0.5*Q*(Q + 1) + P)*L*Q)
    len = Int64(0.5*Q*(Q + 1) + P)
    
    for i in 1:Int64(0.5*Q*(Q + 1) + P)
        I[(lindex + 1):(lindex + len)] = Int64(L*Q + 0.5*Q*(Q + 1) + P - len + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P)
        J[(lindex + 1):(lindex + len)] = L*Q + i
        
        lindex += len
        len -= 1
    end
    
    Tdiag = find(I.==J)
    mu = zeros(d)
    T = speye(d)
    Tp = zeros(Float64,nz)
    it_save = 0
    srand(1)
    epsilon = 1.0e-6
    Egmu = zeros(d)
    Ecmu = zeros(d)
    EgTp = zeros(nz)
    EcTp = zeros(nz)
    LBavg = 0.0
    it = 0
    cnt = 0
    maxLB = -Inf

    while (it<N_iter) & (cnt<tol)
        it += 1     
        s = randn(d)
        g = T*s
        Ts =  A_ldiv_B!(factorize(T'), s)
        theta = mu + Ts
        LBavg += (logh(theta, N, P, L, Q, y, aleph, X, Z_tilde, ll, nu_Sigma, Psi_Sigma, mu_beta, Sigma_beta) + 0.5d*log(2pi) - logdet(LowerTriangular(T)) + 0.5vecdot(s,s))/F

        g += gradlogh(theta, N, P, L, Q, y, aleph, X, Z_tilde, ll, nu_Sigma, Psi_Sigma, mu_beta, Sigma_beta)
        Egmu = rho*Egmu + (1-rho)*g.^2
        cmu = sqrt(Ecmu + epsilon) ./ sqrt(Egmu + epsilon) .* g
        Ecmu = rho*Ecmu + (1-rho)*cmu.^2
        mu += cmu
        
        Tg = A_ldiv_B!(factorize(T), g)
        Tpgrad = -Ts[I].*Tg[J]
        Tpgrad[Tdiag] = diag(T).*Tpgrad[Tdiag]     
        EgTp = rho*EgTp + (1-rho)*Tpgrad.^2
        cTp = sqrt(EcTp + epsilon) ./ sqrt(EgTp + epsilon) .* Tpgrad
        EcTp = rho*EcTp + (1-rho)*cTp.^2
        Tp += cTp
        T = sparse(I,J,Tp,d,d)
        T[diagind(T)] = exp(Tp[Tdiag])
        
        if mod(it,F)==0
            if (LBavg < maxLB) 
                cnt +=1
            elseif (LBavg > maxLB)
                cnt = 0
            end
            maxLB = max(maxLB, LBavg)
            println("Iteration:",it," LB=", round(LBavg,3), " maxLB=", round(maxLB,3), " cnt=", cnt) 
            it_save += 1
            LBavg = 0.0 
        end
    end 
    VA = Dict("T" => T, "mu" => mu)
    return VA  
end

function gvb_get_marginals(N::Int64, P::Int64, L::Int64, Q::Int64, mu::Array{Float64,1}, T::SparseMatrixCSC{Float64,Int64})
    # Gaussian variational Bayes for mixed-effects binomial regression
    # Compute one-dimensional marginals from GVB approximation for theta
    T_mat = Dict("U_11" => zeros(Q, Q, L), 
                 "U_21" => zeros(Int64(0.5*Q*(Q + 1) + P), L*Q), 
                 "U_22" => Array{Float64,2}(T[(L*Q + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P), (L*Q + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P)]))
    
    for l in 1:L
        T_mat["U_11"][:, :, l] = T[((l - 1)*Q + 1):(l*Q), ((l - 1)*Q + 1):(l*Q)]
        T_mat["U_21"][:, ((l - 1)*Q + 1):(l*Q)] = T[(L*Q + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P), ((l - 1)*Q + 1):(l*Q)]
    end
    
    T_inv = Dict("U_11" => zeros(Q, Q, L), 
                 "U_21" => zeros(Int64(0.5*Q*(Q + 1) + P), L*Q), 
                 "U_22" => inv(T_mat["U_22"]))
    
    for l in 1:L
      T_inv["U_11"][:, :, l] = inv(T_mat["U_11"][:, :, l])
      T_inv["U_21"][:, ((l - 1)*Q + 1):(l*Q)] = -inv(T_mat["U_22"])*T_mat["U_21"][:, ((l - 1)*Q + 1):(l*Q)]*inv(T_mat["U_11"][:, :, l])
    end
                 
    Sigma = zeros(Int64(L*Q + 0.5*Q*(Q + 1) + P))
    for l in 1:L
      Sigma[((l - 1)*Q + 1):(l*Q)] = sum(T_inv["U_11"][:, :, l].^2, 1)' + sum(T_inv["U_21"][:, ((l - 1)*Q + 1):(l*Q)].^2, 1)'
    end
    Sigma[(L*Q + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P)] = sum(T_inv["U_22"].^2, 1)'
    
    return(hcat(vcat(mu[1:(L*Q)], mu[Int64(L*Q + 0.5*Q*(Q + 1) + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P)]), 
                vcat(Sigma[1:(L*Q)], Sigma[Int64(L*Q + 0.5*Q*(Q + 1) + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P)])))
end

function gvb_get_samples(N::Int64, P::Int64, L::Int64, Q::Int64, mu::Array{Float64,1}, T::SparseMatrixCSC{Float64,Int64}, M::Int64)
    # Gaussian variational Bayes for mixed-effects binomial regression
    # Generate samples from GVB approximation
    T_mat = Dict("U_11" => zeros(Q, Q, L), 
                 "U_21" => zeros(Int64(0.5*Q*(Q + 1) + P), L*Q), 
                 "U_22" => Array{Float64,2}(T[(L*Q + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P), (L*Q + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P)]))
    
    for l in 1:L
        T_mat["U_11"][:, :, l] = T[((l - 1)*Q + 1):(l*Q), ((l - 1)*Q + 1):(l*Q)]
        T_mat["U_21"][:, ((l - 1)*Q + 1):(l*Q)] = T[(L*Q + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P), ((l - 1)*Q + 1):(l*Q)]
    end
    
    samples = zeros(M, Int64(L*Q + 0.5*Q*(Q + 1) + P))
    for m in 1:M
        s = rand(Normal(), Int64(L*Q + 0.5*Q*(Q + 1) + P))
        s_1 = s[1:(L*Q)]
        s_2 = s[(L*Q + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P)]
        
        T_t_s = zeros(Int64(L*Q + 0.5*Q*(Q + 1) + P))
        for l in 1:L
          T_t_s[((l - 1)*Q + 1):(l*Q)] = (inv(T_mat["U_11"][:, :, l])')*(s_1[((l - 1)*Q + 1):(l*Q)] - (T_mat["U_21"]')[((l - 1)*Q + 1):(l*Q), :]*(inv(T_mat["U_22"])')*s_2)
        end
        T_t_s[(L*Q + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P)] = inv(T_mat["U_22"])'*s_2
        samples[m, :] = mu + T_t_s
    end
    
    u_samples = samples[:, 1:(L*Q)]
    L_tilde_vech_samples = samples[:, (L*Q + 1):Int64(L*Q + 0.5*Q*(Q + 1))]
    beta_samples = samples[:, Int64(L*Q + 0.5*Q*(Q + 1) + 1):Int64(L*Q + 0.5*Q*(Q + 1) + P)]
    
    Sigma_samples = zeros(M, Int64(0.5*Q*(Q + 1)))
    for m in 1:M
      L_tilde_vech = L_tilde_vech_samples[m, :]
      L_tilde = vech_inv(L_tilde_vech, Q)
      L_mat = L_tilde
      L_mat[diagind(L_mat)] = exp(L_mat[diagind(L_mat)])
      Sigma = L_mat*L_mat'
      Sigma_samples[m, :] = vech(Sigma, Q)
    end
    
    return(hcat(u_samples, beta_samples, Sigma_samples))
end

y_df = CSV.read("gvb_data/y.csv", delim=",", header=false)
aleph_df = CSV.read("gvb_data/aleph.csv", delim=",", header=false)
X_df = CSV.read("gvb_data/X.csv", delim=",", header=false)
Z_tilde_df = CSV.read("gvb_data/Z_tilde.csv", delim=",", header=false)
ll_df = CSV.read("gvb_data/ll.csv", delim=",", header=false)
nu_Sigma_df = CSV.read("gvb_data/nu_Sigma.csv", delim=",", header=false)
Psi_Sigma_df = CSV.read("gvb_data/Psi_Sigma.csv", delim=",", header=false)
mu_beta_df = CSV.read("gvb_data/mu_beta.csv", delim=",", header=false)
Sigma_beta_df = CSV.read("gvb_data/Sigma_beta.csv", delim=",", header=false)
n_eval_samples_df = CSV.read("gvb_data/n_eval_samples.csv", delim=",", header=false)

y = Array{Float64,1}(Array(y_df[1]))
aleph = Array{Float64,1}(Array(aleph_df[1]))
X = Array{Float64,2}(get.(Array(X_df)))
Z_tilde = Array{Float64,2}(get.(Array(Z_tilde_df)))
ll = Array{Int64,1}(Array(ll_df[1]))
nu_Sigma = Float64(Array(nu_Sigma_df[1])[1])
Psi_Sigma = Array{Float64,2}(get.(Array(Psi_Sigma_df)))
mu_beta = Array{Float64,1}(Array(mu_beta_df[1]))
Sigma_beta = Array{Float64,2}(get.(Array(Sigma_beta_df)))
n_eval_samples = Int64(Array(n_eval_samples_df[1])[1])

N = size(X, 1)
P = size(X, 2)
L = maximum(ll)
Q = size(Z_tilde, 2)

if mode == "time_1"
  # Compile time associated with initial runs of functions
  gvb_res = gvb(N, P, L, Q, y, aleph, X, Z_tilde, ll, nu_Sigma, Psi_Sigma, mu_beta, Sigma_beta, Int64(2e5), 0.95, 2500, 3)
  gvb_marginals = gvb_get_marginals(N, P, L, Q, gvb_res["mu"], gvb_res["T"])
  gvb_samples = gvb_get_samples(N, P, L, Q, gvb_res["mu"], gvb_res["T"], n_eval_samples)
elseif mode == "time_2"
  # Compile time associated with initial runs of functions
  gvb_res = gvb(N, P, L, Q, y, aleph, X, Z_tilde, ll, nu_Sigma, Psi_Sigma, mu_beta, Sigma_beta, Int64(2e5), 0.95, 2500, 3)
  gvb_marginals = gvb_get_marginals(N, P, L, Q, gvb_res["mu"], gvb_res["T"])
  gvb_samples = gvb_get_samples(N, P, L, Q, gvb_res["mu"], gvb_res["T"], n_eval_samples)
  
  # Time the second run
  gvb_res = gvb(N, P, L, Q, y, aleph, X, Z_tilde, ll, nu_Sigma, Psi_Sigma, mu_beta, Sigma_beta, Int64(2e5), 0.95, 2500, 3)
  gvb_marginals = gvb_get_marginals(N, P, L, Q, gvb_res["mu"], gvb_res["T"])
  gvb_samples = gvb_get_samples(N, P, L, Q, gvb_res["mu"], gvb_res["T"], n_eval_samples)
elseif mode == "full"
  gvb_res = gvb(N, P, L, Q, y, aleph, X, Z_tilde, ll, nu_Sigma, Psi_Sigma, mu_beta, Sigma_beta, Int64(2e5), 0.95, 2500, 3)
  gvb_marginals = gvb_get_marginals(N, P, L, Q, gvb_res["mu"], gvb_res["T"])
  gvb_samples = gvb_get_samples(N, P, L, Q, gvb_res["mu"], gvb_res["T"], n_eval_samples)

  writecsv("gvb_data/marginals.csv", gvb_marginals)
  writecsv("gvb_data/samples.csv", gvb_samples)
end
