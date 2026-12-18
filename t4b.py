from core import *
from scipy.optimize import minimize
from scipy.linalg import expm
rng=np.random.default_rng(7)
def Rgrid(coin,rho,F1,F2):
    A=coin[:2,:2];B=coin[:2,2:];C=coin[2:,:2];D=coin[2:,2:]
    n=F1.size
    M=np.zeros((n,2,2),complex);M[:,0,0]=-rho*np.exp(1j*F1.ravel());M[:,1,1]=-rho*np.exp(1j*F2.ravel())
    X=np.linalg.inv(np.eye(2)-D@M)
    S=A+B@M@X@C
    return (abs(S[:,0,0])**2).reshape(F1.shape)
def peak_slope(coin,rho,N=241):
    # phi window where resonance sits is unknown for perturbed coin: scan full torus coarse then local
    g=np.linspace(0,2*np.pi,N,endpoint=False);h=g[1]-g[0]
    F1,F2=np.meshgrid(g,g)
    R=Rgrid(coin,rho,F1,F2)
    dR=np.abs(np.roll(R,-1,1)-np.roll(R,1,1))/(2*h)
    ids=np.argsort(-dR.ravel())[:3]
    best=0
    for i in ids:
        j,k=np.unravel_index(i,dR.shape)
        f=lambda p:-abs(Rgrid(coin,rho,np.array([p[0]+1e-6]),np.array([p[1]]))[0]-Rgrid(coin,rho,np.array([p[0]-1e-6]),np.array([p[1]]))[0])/2e-6
        r=minimize(f,[g[k],g[j]],method='Nelder-Mead',options={'xatol':1e-9,'fatol':1e-11,'maxiter':1500})
        best=max(best,-r.fun)
    return best
def perturb(eta):
    H=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4));H=(H+H.conj().T)/2;H/=np.linalg.norm(H,2)
    return G@expm(1j*eta*H)
rho=0.99
print("eta <Smax> std <sigma1> <1-sigma1> pred1/(8(1-rho s1)) corr(S,s1)",flush=True)
for eta in [0,0.05,0.1,0.2,0.3]:
    S=[];s1=[]
    for _ in range(25):
        c=perturb(eta) if eta>0 else G.astype(complex)
        s1.append(np.linalg.svd(c[2:,2:],compute_uv=False)[0]); S.append(peak_slope(c,rho))
    S=np.array(S);s1=np.array(s1)
    print(f"{eta:.2f} {S.mean():.2f} {S.std():.2f} {s1.mean():.5f} {(1-s1).mean():.5f} {np.mean(1/(8*(1-rho*s1))):.2f} {np.corrcoef(S,s1)[0,1] if eta>0 else 0:.2f}",flush=True)
