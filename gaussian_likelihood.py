import numpy as np
import scipy.optimize
from scipy.linalg import toeplitz
from scipy.stats import multivariate_normal
from scipy.optimize import minimize

m = 1000
p = 3
n = m-p
X = np.zeros(m)

#iid normal noise
eps = np.random.randn(m)

#simulate AR(p) model, p=3
for t in range(3, m):
    X[t] = 0.5*X[t-1] + 0.3*X[t-2] + 0.1*X[t-3] + eps[t]
    #the first p values of X are zero, so we get rid of them
    Z = X[3:]


#now we need the likelihood function
#we want to estimate the coefficients [0.6, 0.3, 0.3, 0.1] and the noise variance 1
#assuming causality the joint density is multivariate normal
#the density depends on the parameters we'd like to estimate
#we need the covariance matrix C_p(a) for the density

def cov_mtrx(a):
    # given the AR coeff. a and noise variance sigma2 we can compute C_p(a)

    A = np.array([[1, -a[0], -a[1], -a[2]],
                  [-a[0], 1 - a[1], -a[2], 0],
                  [-a[1], -a[2], 1 - a[0], 0],
                  [-a[2], -a[1], -a[0], 1]])

    b = np.array([1, 0, 0, 0])

    gamma = np.linalg.solve(A, b)

    # we compute C_p(a), the covariance matrix of X_1:p with noise variance 1
    C_3 = toeplitz(gamma[:3])

    return C_3

#we need the residuals to compute the conditional densities

def residual(a, Z):
    residual = np.zeros(n)
    for t in range(p, n):
        residual[t] = Z[t] - a @ Z[t - 3:t][::-1]
    res = residual[3:]

    return  res


def exact_density(a, sigma2, Z):

    C_3 = cov_mtrx(a)

    #now we need the denities of e_t(a) ~ N(x_t-a^Tw_t, sigma2)
    #e_t(a) = x_t - a^T[x_t-1, x_t-2, x_t-3], t=p+1,...,n
    
    res = residual(a, Z)

    #start computing densities

    f_initial = multivariate_normal.pdf(Z[:3], mean=np.zeros(3), cov=sigma2*C_3)

    f_residual = (2*np.pi*sigma2)**((p-n)/2)*np.exp(-np.sum(res**2) / (2*sigma2))

    return f_initial * f_residual

def loglikelihood(a, sigma2, Z):
    #same computation as in exact_likelihood, but we return the log densities

    C_3 = cov_mtrx(a)

    # now we need the densities of e_t(a) ~ N(x_t-a^Tw_t, sigma2)
    # e_t(a) = x_t - a^T[x_t-1, x_t-2, x_t-3], t=p+1,...,n

    residual = np.zeros(n)
    for t in range(p, n):
        residual[t] = Z[t] - a @ Z[t - 3:t][::-1]
    res = residual[3:]

    # start computing densities

    f_initial = multivariate_normal.logpdf(Z[:3], mean=np.zeros(3), cov=sigma2 * C_3)

    f_residual = ((p-n)/2)*np.log(2*np.pi*sigma2) - np.sum(res**2)/(2*sigma2)

    return f_initial + f_residual

a = np.array([0.5, 0.3, 0.1])
sigma2 = 1
C_3 = cov_mtrx(a)
res = residual(a, Z)


#now we profile out sigma2 to reduce the dimension of the optimization problem
#sigma_hat = Q_n(a)/n, Q_n(a) = x_1:p^TC_p^-1x_1:p + S_n(a)

Q_n = Z[:3] @ np.linalg.solve(C_3, Z[:3]) + np.sum(res**2)

#finally we can compute the AR coeff. estimator

#initialize
initial = np.array([0.1, 0.1, 0.1])

def objective(a):
    roots = np.polynomial.polynomial.polyroots(np.r_[1, -a])

    if np.any(np.abs(roots) <= 1 + 1e-10):
        return np.inf

    C_3 = cov_mtrx(a)
    res = residual(a, Z)

    Q_n = Z[:3] @ np.linalg.solve(C_3, Z[:3]) + np.sum(res ** 2)

    if Q_n <= 0 or np.linalg.det(C_3) <= 0:
        return np.inf

    return n * np.log(Q_n/n) + np.log(np.linalg.det(C_3))

result = minimize(objective, x0=initial, method='Nelder-Mead')

a_hat = result.x
sigma2_hat = (Z[:3] @ np.linalg.solve(cov_mtrx(a_hat), Z[:3]) + np.sum(res**2))/n

print('AR coeff. estimator:', a_hat)
print('Noise variance estimate:', sigma2_hat)



