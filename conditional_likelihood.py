import numpy as np
from scipy.optimize import minimize

#if we condition on the first p values of the observation, the initial density contribution
#becomes a constant, and the rest is described by the normally distributed residuals e_t(a)

#unconstrained conditional likelihood gives least-squares estimate

m = 10000
p = 3
n = m-p

#AR(3) process

X = np.zeros(m)
eps = np.random.randn(m)

for t in range(3, m):
    X[t] = 0.5*X[t-1] + 0.3*X[t-2] + 0.1*X[t-3] + eps[t]
Z = X[3:]

#the conditional likelihood depends on the AR poly. coeff. a and the noise var sigma^2
#we also need to compute the residuals e_t(a) = x_t - a^Tw_t

def residuals(a):
    res = np.zeros(n)
    for t in range(p, n):
        res[t] = Z[t] - a @ Z[t-3:t][::-1]
    return res[3:]

#we can start defining the objective function S_n to be minimized

def objective(a):
    res = residuals(a)
    S_n = np.sum(res**2)

    return S_n

initial = np.array([0.1, 0.1, 0.1])

result = minimize(objective, x0=initial, method='BFGS')

#AR coeff. estimate
a_hat = result.x

#plug the AR coeff. estimate back to noise var estimate
sigma_hat = result.fun / (n-p)

print('AR poly. coeff. estimate:', a_hat) #should be around [0.5, 0.3, 0.1]
print('noise variance estimate:', sigma_hat) #should be around 1






