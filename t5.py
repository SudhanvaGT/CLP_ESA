from core import *
from scipy.optimize import minimize
# --- leading-order scaled constants ---
def RT_s(X,Y): 
    d=(1+Y)**2+X**2; return (1+X**2)/d, Y**2/d
def Fs(p):
    X,Y=p;h=1e-6
    R,T=RT_s(X,Y);Rp,Tp=RT_s(X+h,Y);Rm,Tm=RT_s(X-h,Y)
    return -(((Rp-Rm)/2/h)**2/R+((Tp-Tm)/2/h)**2/T)/4
def Ss(p):
    X,Y=p;h=1e-6
    return -abs((RT_s(X+h,Y)[0]-RT_s(X-h,Y)[0])/2/h)/2
best=min((minimize(Fs,[a,b],method='Nelder-Mead',options={'xatol':1e-10,'fatol':1e-14}) for a in [.3,1,2] for b in [.2,.7,1.5]),key=lambda r:r.fun)
print("F const c_F (F_max ~ c_F/eps^2):",-best.fun,best.x)
bs=min((minimize(Ss,[a,b],method='Nelder-Mead',options={'xatol':1e-10,'fatol':1e-14}) for a in [.3,1,2] for b in [.2,.7,1.5]),key=lambda r:r.fun)
print("S const (S_max ~ c_S/eps):",-bs.fun,bs.x,"R at opt",RT_s(*bs.x)[0], "sqrt3-1=",3**.5-1)
# --- numerics F_max vs eps with fit ---
def Rt(f1,f2,rho1,rho2):
    ta=tau(f1,f2,rho1,rho2);return abs(ta-1)**2/4,abs(ta+1)**2/4
def sl(p,r1,r2,h=1e-7): return abs(Rt(p[0]+h,p[1],r1,r2)[0]-Rt(p[0]-h,p[1],r1,r2)[0])/(2*h)
def FI(p,r1,r2,h=1e-7):
    Rp,Tp=Rt(p[0]+h,p[1],r1,r2);Rm,Tm=Rt(p[0]-h,p[1],r1,r2);R,T=Rt(p[0],p[1],r1,r2)
    return ((Rp-Rm)/2/h)**2/R+((Tp-Tm)/2/h)**2/T
def opt(fun,r1,r2,e):
    s=np.sqrt(e);best=None
    for a in [(1.05,-1.2),(-1.05,1.2),(0.8,-0.8),(-.8,.8)]:
        o=minimize(lambda p:-fun(p,r1,r2),[a[0]*s,a[1]*s],method='Nelder-Mead',options={'xatol':1e-11,'fatol':1e-13,'maxiter':5000})
        if best is None or o.fun<best.fun:best=o
    return -best.fun,best.x
eps=np.array([0.1,0.05,0.02,0.01,0.005,0.002,0.001,0.0005,0.0002])
Fm=[];Sm=[]
for e in eps:
    Fm.append(opt(FI,1-e,1-e,e)[0]);Sm.append(opt(sl,1-e,1-e,e)[0])
Fm=np.array(Fm);Sm=np.array(Sm)
A=np.vstack([1/eps**2,1/eps**1.5,1/eps]).T
cf=np.linalg.lstsq(A[eps<0.03],Fm[eps<0.03],rcond=None)[0];print("F fit a,b,c",cf)
print("eps, Fmax, Fmax*eps^2, Smax, S*eps");
for i,e in enumerate(eps):print(e,Fm[i],Fm[i]*e*e,Sm[i],Sm[i]*e)
np.save('lawdata.npy',np.vstack([eps,Fm,Sm]))
# --- asymmetric arm loss at fixed mean epsilon ---
print("asymmetry: rho1,rho2, Smax, pred(1-sqrt(r1r2)), pred(1-mean)")
for d in [0,0.002,0.005,0.008,0.01]:
    r1,r2=0.99+d,0.99-d
    S,_=opt(sl,r1,r2,0.01)
    print(r1,r2,S,1/(8*(1-np.sqrt(r1*r2)))+0.26/np.sqrt(1-np.sqrt(r1*r2)),1/(8*(1-(r1+r2)/2)))
