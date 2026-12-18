import numpy as np
G=0.5*np.ones((4,4))-np.eye(4)
def Gth(th):
    g=G.astype(complex).copy()
    e=np.exp(1j*th)/2
    g[0,2]=g[0,3]=g[1,2]=g[1,3]=e
    g[2,0]=g[3,0]=g[2,1]=g[3,1]=e
    return g
def smat(f1,f2,rho1=1.,rho2=1.,coin=G):
    A=coin[:2,:2];B=coin[:2,2:];C=coin[2:,:2];D=coin[2:,2:]
    M=-np.diag([rho1*np.exp(1j*f1),rho2*np.exp(1j*f2)])
    return A+B@M@np.linalg.inv(np.eye(2)-D@M)@C
def RT(f1,f2,rho1=1.,rho2=1.,coin=G):
    S=smat(f1,f2,rho1,rho2,coin)
    return abs(S[0,0])**2,abs(S[1,0])**2
def paper_rt(f1,f2):
    z1,z2=np.exp(1j*f1),np.exp(1j*f2)
    B=(z1+z2)/2;C=(z1-z2)/2
    r=C**2/(2*B-2)-B/2-.5; t=C**2/(2*B-2)-B/2+.5
    return r,t
def tau(f1,f2,rho1=1.,rho2=1.,th=0.):
    B=(rho1*np.exp(1j*f1)+rho2*np.exp(1j*f2))/2
    return np.exp(2j*th)*(1-(1-rho1*rho2*np.exp(1j*(f1+f2)))/(1-B))
