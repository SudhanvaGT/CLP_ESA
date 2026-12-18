from core import *
from scipy.optimize import minimize_scalar
# N2: lossless F = chi'^2 = P^2
def chi(f1,f2): return np.angle(tau(f1,f2))
for f2 in [0.3,0.7,1.2,1.8]:
    m=(5-4*np.cos(f2))**-.5
    x=np.linspace(0,2*np.pi,2000001)
    r,t=paper_rt(x,f2); R=abs(r)**2;T=abs(t)**2
    dR=np.gradient(R,x);dT=np.gradient(T,x)
    with np.errstate(all='ignore'):
        F=np.where((R>1e-12)&(T>1e-12),dR**2/R+dT**2/T,0)
    # chi' via unwrap
    c=np.unwrap(chi(x,f2)); P2=np.gradient(c,x)**2
    phi_star=(f2-np.angle(2*np.exp(1j*f2)-1))%(2*np.pi)
    ix=np.argmax(P2)
    mean=np.mean(P2[:-1])
    # width of 90% of peak
    above=P2>=0.9*P2.max(); w=above.sum()*(x[1]-x[0])
    wc=4*np.arcsin(0.1163*(1-m)/np.sqrt(m))
    print(f"f2={f2}: m={m:.4f} Fmax num={P2.max():.2f}/FI={F.max():.2f} closed={((1+m)/(1-m))**2:.2f} peak pos num={x[ix]:.4f} cf={phi_star:.4f} mean num={mean:.3f} cf={(1+m*m)/(1-m*m):.3f} 90%w num={w:.4f} cf={wc:.4f} median F={np.median(P2):.4f}")
