import numpy as np
from scipy.optimize import least_squares
d=np.load('digit_black.npy'); x,y=d[:,0],d[:,1]
def Rf(f1,f2,rho):
    z1=np.exp(1j*f1);z2=np.exp(1j*f2);B=rho*(z1+z2)/2
    ta=1-(1-rho*rho*z1*z2)/(1-B);return abs(ta-1)**2/4
def fun(p):
    f2,rho,a,b,s,dc=p
    return s*Rf(a*x+b,f2,min(rho,1.))+dc-y
rng=np.random.default_rng(5);best=None
for k in range(600):
    p0=[rng.uniform(0.02,3.1),rng.uniform(.93,1),rng.uniform(.96,1.0),rng.uniform(-3.1,3.1),1,0]
    o=least_squares(fun,p0,bounds=([0,0.9,0.96,-4,0.97,-0.04],[3.3,1.0,1.0,4,1.03,0.04]),max_nfev=300)
    if best is None or o.cost<best.cost:best=o
p=best.x;print("f2,rho,a,b,s,dc",p,"rmse",np.sqrt(2*best.cost/len(x)))
np.save('fitp4.npy',p)
