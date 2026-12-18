from core import *
from scipy.optimize import minimize, differential_evolution
def Rt(f1,f2,rho):
    ta=tau(f1,f2,rho,rho);return abs(ta-1)**2/4,abs(ta+1)**2/4
def Fmat(p,rho,h=1e-6):
    f1,f2=p
    R,T=Rt(f1,f2,rho)
    gR=np.array([(Rt(f1+h,f2,rho)[0]-Rt(f1-h,f2,rho)[0]),(Rt(f1,f2+h,rho)[0]-Rt(f1,f2-h,rho)[0])])/(2*h)
    gT=np.array([(Rt(f1+h,f2,rho)[1]-Rt(f1-h,f2,rho)[1]),(Rt(f1,f2+h,rho)[1]-Rt(f1,f2-h,rho)[1])])/(2*h)
    return np.outer(gR,gR)/R+np.outer(gT,gT)/T
def crit(q,rho,kind):
    F=0.5*(Fmat(q[:2],rho)+Fmat(q[2:],rho))   # per incident photon, N/2 per channel
    d=np.linalg.det(F)
    if d<=1e-12: return 1e6
    if kind=='tr': return np.trace(np.linalg.inv(F))
    if kind=='c11': return np.linalg.inv(F)[0,0]
    return -np.log(d)
print("MZI pair (N/2 each): Tr F^-1 per 1/N =",2*(1/0.5),"; (F^-1)_11 =",1/0.5)
out={}
for rho in [0.98,0.99,0.995]:
    e=1-rho;s=np.sqrt(e)
    for kind in ['tr','c11']:
        best=None
        for seed in range(8):
            r=differential_evolution(lambda q:crit(q,rho,kind),[(-4*s,4*s)]*4,seed=seed,tol=1e-9,maxiter=300,popsize=25,polish=True)
            if best is None or r.fun<best.fun:best=r
        q=best.x;F=0.5*(Fmat(q[:2],rho)+Fmat(q[2:],rho));w=np.linalg.eigvalsh(F)
        g1=Fmat(q[:2],rho);g2=Fmat(q[2:],rho)
        print(f"rho={rho} {kind}: crit*(N)={best.fun:.4f} (MZI pair={4 if kind=='tr' else 2}) eig F={w} q={q} cond={w[1]/w[0]:.1f} single-channel eig {np.linalg.eigvalsh(g1)}")
        out[(rho,kind)]=(best.fun,q)
# lossless rank check at generic point
F0=Fmat((0.3,0.5),0.999999);print("near-lossless single-channel eig:",np.linalg.eigvalsh(F0))
