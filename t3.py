from core import *
from scipy.optimize import minimize
def Rt(f1,f2,rho):
    ta=tau(f1,f2,rho,rho); return abs(ta-1)**2/4, abs(ta+1)**2/4
def slope(p,rho,h=1e-6):
    f1,f2=p
    return abs(Rt(f1+h,f2,rho)[0]-Rt(f1-h,f2,rho)[0])/(2*h)
def FI(p,rho,h=1e-6):
    f1,f2=p
    Rp,Tp=Rt(f1+h,f2,rho);Rm,Tm=Rt(f1-h,f2,rho);R,T=Rt(f1,f2,rho)
    return ((Rp-Rm)/(2*h))**2/R+((Tp-Tm)/(2*h))**2/T
def peak(fun,rho,eps):
    best=(0,None)
    # search on grid scaled by eps near corner (|phi|<~ few sqrt(eps))
    s=6*np.sqrt(eps)+0.02
    g1=np.linspace(-s,s,121); g2=np.linspace(-s,s,121)
    X,Y=np.meshgrid(g1,g2)
    V=np.vectorize(lambda a,b:fun((a,b),rho))(X,Y)
    i=np.unravel_index(np.nanargmax(V),V.shape)
    x0=[X[i],Y[i]]
    r=minimize(lambda p:-fun(p,rho),x0,method='Nelder-Mead',options={'xatol':1e-10,'fatol':1e-12,'maxiter':4000})
    return -r.fun,r.x
print("rho  eps  Smax_num  1/(8e)+0.26/sqrt(e)  1/(8e)   0.130/e+1.24   Fmax  0.045/e^2")
for rho in [0.9,0.95,0.98,0.99,0.995,0.998,0.999]:
    e=1-rho
    S,x=peak(slope,rho,e); F,xf=peak(FI,rho,e)
    print(f"{rho} {e:.3f} {S:.3f} {1/(8*e)+0.26/np.sqrt(e):.3f} {1/(8*e):.3f} {0.130/e+1.24:.3f} {F:.1f} {0.045/e**2:.1f}  x*={x}")
