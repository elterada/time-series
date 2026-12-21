import numpy as np

n = 10000
X = np.zeros(n)

def yule_walker(X,p):

    #compute the ACVF
    gamma = np.zeros(p+1)
    for k in range(p+1):
        gamma[k] = np.sum(X[k:] * X[:n-k]) / n

    #compute the covariance matrix
    Gamma = np.zeros((p,p))
    for i in range(p):
        for j in range(p):
            Gamma[i,j] = gamma[abs(i-j)]

    #solve for the AR poly. coefficients
    phi = np.linalg.solve(Gamma, gamma[1:])

    #get the noise variance estimate
    sigma2 = gamma[0] - phi @ gamma[1:]

    return phi, sigma2


#example AR(2)
eps = np.random.randn(n)
for t in range(2,n):
    X[t] = 0.6 * X[t-1] + 0.3 * X[t-2] + eps[t] #this leaves the first 2 values 0

phi, sigma2 = yule_walker(X, 2)

print('AR poly. coefficient estimates:', phi) #should be close to [0.6, 0.3]
print('Noise variance estimate:', sigma2) #should be close to 1