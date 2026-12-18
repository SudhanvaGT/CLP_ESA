import numpy as np, json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle
from scipy.optimize import minimize, minimize_scalar, brentq
from core import *
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':7.5,'axes.titlesize':8,'axes.labelsize':8,
 'legend.fontsize':6.6,'xtick.labelsize':7,'ytick.labelsize':7,'lines.linewidth':1.0,'axes.linewidth':0.5,'figure.dpi':200,'legend.frameon':False})
res={}
def Rf(f1,f2,r1=1.,r2=1.):
    ta=tau(f1,f2,r1,r2);return abs(ta-1)**2/4
def RTf(f1,f2,r1,r2):
    ta=tau(f1,f2,r1,r2);return abs(ta-1)**2/4,abs(ta+1)**2/4
pi=np.pi
C=['#1f4e79','#c0392b','#2e8b57','#8e44ad','#e67e22','#555555']
# ---------- Fig2 bulk ----------
fig,axs=plt.subplots(1,3,figsize=(7.1,2.15))
ph=np.linspace(0,2*pi,4001)
for f2,c in zip([1,.75,.5,.25],C):
    axs[0].plot(ph/pi,Rf(ph,f2*pi),color=c,label=f'$\\varphi_2/\\pi={f2}$')
axs[0].plot(ph/pi,(1+np.cos(ph-1.5))/2,'k--',lw=0.7,label='MZI');axs[0].set_xlabel('$\\varphi_1/\\pi$');axs[0].set_ylabel('reflection $R$');axs[0].legend(loc='lower left');axs[0].set_title('(a) Model reflection, $\\rho=1$')
d=np.load('digit_black.npy');p=np.load('fitp4.npy')
xx=np.linspace(0,12.1,3000);f2,rho,a,b,s,dc=p
axs[1].plot(d[:,0],d[:,1],'k.',ms=1.8,label='measured, Fig. 5 of [1]')
axs[1].plot(xx,s*Rf(a*xx+b,f2,min(rho,1))+dc,color=C[1],label=f'model fit, $\\varphi_2={f2:.2f}$ rad')
axs[1].set_xlabel('scan phase (rad)');axs[1].set_ylabel('reflected intensity (norm.)');axs[1].set_ylim(0,1.5);axs[1].legend(loc='upper center',ncol=1);axs[1].set_title('(b) Digitised data vs best fit')
rm=np.sqrt(np.mean((s*Rf(a*d[:,0]+b,f2,min(rho,1))+dc-d[:,1])**2));res['bulk_fit']=dict(phi2=f2,rho=rho,a=a,b=b,s=s,dc=dc,rmse=rm)
Vd=(d[:,1].max()-d[:,1].min())/(d[:,1].max()+d[:,1].min());res['V_data']=Vd;res['Rmin_data']=d[:,1].min()
# ratio vs phi2
D=0.15;f2g=np.linspace(0.05,3.1,150);phf=np.linspace(0,2*pi,60001);n=int(D/(phf[1]-phf[0]))
def ratio(f2,r=1.):
    R=Rf(phf,f2,r,r);return np.abs(R[n:]-R[:-n]).max()/np.sin(D/2)
for r,c,l in [(1.,C[0],'$\\rho=1$'),(0.99,C[2],'$\\rho=0.99$'),(0.98,C[4],'$\\rho=0.98$')]:
    axs[2].plot(f2g,[ratio(x,r) for x in f2g],color=c,label=l)
axs[2].axhline(12.6,color='k',ls='--',lw=0.6);axs[2].text(1.4,13.0,'reported in [1]: 12.6',fontsize=6.6);axs[2].set_xlabel('$\\varphi_2$ (rad)');axs[2].set_ylabel('intensity-change ratio vs MZI');axs[2].legend(loc='center right');axs[2].set_title('(c) Ratio for $\\Delta\\varphi=0.15$ rad')
phi2_126=brentq(lambda x:ratio(x)-12.6,0.05,2.0);res['phi2_for_12.6']=phi2_126
def smax_loss0(f2,r=1.):
    R=Rf(phf,f2,r,r);return np.abs(np.gradient(R,phf)).max()
res['phi2_for_slope7_lossless']=brentq(lambda x:smax_loss0(x)-7,0.05,2.0)
res['slope_at_phi2_for_12.6']=smax_loss0(phi2_126)
res['ratio_rho98_phi2_0.35']=ratio(0.35,0.98)
fig.tight_layout();fig.savefig('f2.png',dpi=220);plt.close(fig)
# ---------- Fig3 Poisson kernel ----------
fig,axs=plt.subplots(1,3,figsize=(7.1,2.15))
x=np.linspace(0,2*pi,200001)
for f2,c in zip([0.3,0.7,1.2,1.8],C):
    m=(5-4*np.cos(f2))**-.5;ta=tau(x,f2);chi=np.unwrap(np.angle(ta));F=np.gradient(chi,x)**2
    P=(1-m*m)/(1-2*m*np.cos(x-(f2-np.angle(2*np.exp(1j*f2)-1)))+m*m)
    axs[0].semilogy(x/pi,np.maximum(F,1e-4),color=c,label=f'$\\varphi_2={f2}$');axs[0].semilogy(x[::9000]/pi,P[::9000]**2,'o',ms=2,mfc='none',color=c)
axs[0].set_ylim(1e-4,2e3);axs[0].set_xlabel('$\\varphi_1/\\pi$');axs[0].set_ylabel('$F$ per photon');axs[0].legend(loc='upper left',ncol=2);axs[0].set_title('(a) $F$: numeric (line), $P^2$ (markers)')
f2s=np.linspace(0.15,3.0,60);mm=(5-4*np.cos(f2s))**-.5
Fmean=[];Fmed=[];Fmax=[]
xx=np.linspace(0,2*pi,40001)
for f2 in f2s:
    chi=np.unwrap(np.angle(tau(xx,f2)));F=np.gradient(chi,xx)**2;Fmean.append(F[:-1].mean());Fmed.append(np.median(F));Fmax.append(F.max())
axs[1].semilogy(f2s,Fmax,color=C[0],label='peak $((1+m)/(1-m))^2$');axs[1].semilogy(f2s,(1+mm**2)/(1-mm**2),'k--',lw=0.8,label='mean $(1+m^2)/(1-m^2)$')
axs[1].semilogy(f2s,Fmean,'k.',ms=1.5);axs[1].semilogy(f2s,Fmed,color=C[1],label='median (numeric)');axs[1].axhline(1,color='gray',lw=0.6,ls=':');axs[1].text(0.2,1.3,'MZI ($F=1$)',fontsize=5.5)
axs[1].set_xlabel('$\\varphi_2$ (rad)');axs[1].set_ylabel('$F$ per photon');axs[1].legend(loc='upper right');axs[1].set_title('(b) Peak, mean and median of $F$')
res['F_table']=[]
for f2 in [0.3,0.7,1.2,1.8]:
    m=(5-4*np.cos(f2))**-.5;chi=np.unwrap(np.angle(tau(x,f2)));F=np.gradient(chi,x)**2
    res['F_table'].append(dict(phi2=f2,m=m,Fmax=((1+m)/(1-m))**2,Fmax_num=F.max(),mean=(1+m*m)/(1-m*m),mean_num=F[:-1].mean(),median=float(np.median(F)),width=4*np.arcsin(.1163*(1-m)/np.sqrt(m)),width_num=float((F>=.9*F.max()).sum()*(x[1]-x[0]))))
# panel c: area law : integral of P over a window vs half-width
for f2,c in zip([0.3,0.7,1.2,1.8],C):
    m=(5-4*np.cos(f2))**-.5;w=np.linspace(0.001,pi,400)
    cum=2*np.arctan(((1+m)/(1-m))*np.tan(w/2))/pi   # fraction of area within |dphi|<w
    axs[2].plot(w,cum,color=c,label=f'$m={m:.2f}$')
axs[2].set_xlabel('half-window $w$ (rad)');axs[2].set_ylabel('fraction of total area');axs[2].set_xscale('log');axs[2].legend(loc='upper left');axs[2].set_title('(c) Area of $P$ near the peak')
fig.tight_layout();fig.savefig('f3.png',dpi=220);plt.close(fig)
# ---------- Fig4 loss law ----------
eps,Fm,Sm=np.load('lawdata.npy')
fig,axs=plt.subplots(1,3,figsize=(7.1,2.15))
ee=np.logspace(-4,-0.9,100)
axs[0].loglog(eps,Sm,'o',color=C[0],ms=3,label='exact optimisation');axs[0].loglog(ee,1/(8*ee),color=C[2],ls='--',label='$1/8\\epsilon$')
axs[0].loglog(ee,1/(8*ee)+0.26/np.sqrt(ee),color=C[1],label='$1/8\\epsilon+0.26/\\sqrt{\\epsilon}$');axs[0].loglog(ee,0.5+0*ee,'k',lw=.5)
axs[0].set_xlabel('round-trip loss $\\epsilon=1-\\rho_{\\mathrm{tot}}$');axs[0].set_ylabel('peak slope $S_{\\max}$');axs[0].legend(loc='upper right');axs[0].set_title('(a) Peak slope vs loss')
# MZI best-case
def Fmzi(n,e):
    a2=np.exp(-2*e*n);return n*n*2*a2/(1+a2)
nopt=[minimize_scalar(lambda n:-Fmzi(n,e),bounds=(1,4000/ (e*100) ),method='bounded').x for e in ee]
Fopt=[Fmzi(n,e) for n,e in zip(nopt,ee)]
axs[1].loglog(eps,Fm,'o',color=C[0],ms=3,label='GMI peak $F$ (numerics)');axs[1].loglog(ee,0.04445/ee**2,color=C[2],ls='--',label='$0.0444/\\epsilon^2$')
axs[1].loglog(ee,Fopt,color=C[1],label='best-case MZI, $0.241/\\epsilon^2$');axs[1].loglog(ee,1/(np.e**2*ee**2),color=C[3],ls=':',label='balanced MZI, $1/e^2\\epsilon^2$')
axs[1].set_xlabel('$\\epsilon$');axs[1].set_ylabel('maximum $F$ per photon');axs[1].legend(loc='lower left');axs[1].set_title('(b) Peak information vs MZI')
# footprint: MZI round trips needed to match GMI peak F, and GMI mean passes sqrt(F)
neq=[]
for e,F in zip(eps,Fm):
    try:neq.append(brentq(lambda n:Fmzi(n,e)-F,1e-3,minimize_scalar(lambda n:-Fmzi(n,e),bounds=(1,40/e),method='bounded').x))
    except Exception: neq.append(np.nan)
axs[2].loglog(eps,neq,'s-',color=C[1],ms=3,label='MZI length for equal $F$');axs[2].loglog(eps,1+0*eps,'k',lw=0.5,label='GMI: one round trip')
axs[2].set_xlabel('$\\epsilon$');axs[2].set_ylabel('MZI round trips');axs[2].legend(loc='lower left');axs[2].set_title('(c) Arm length needed by an MZI')
res['law']=dict(eps=eps.tolist(),F=Fm.tolist(),S=Sm.tolist(),neq=[float(v) for v in neq])
fig.tight_layout();fig.savefig('f4.png',dpi=220);plt.close(fig)
# ---------- Fig5 mirrors ----------
rng=np.random.default_rng(11)
kap=np.linspace(0.3,0.7,200)
fig,axs=plt.subplots(1,3,figsize=(7.1,2.15))
axs[0].plot(kap,4*kap*(1-kap),color=C[0]);axs[0].set_xlabel('coupler power ratio $\\kappa$');axs[0].set_ylabel('reflectivity $R/\\eta$');axs[0].set_ylim(0.9,1.005)
kk=0.5+rng.normal(0,0.03,20000);Rl=4*kk*(1-kk);axs[0].axvspan(0.44,0.56,color=C[1],alpha=0.15);axs[0].set_title('(a) Loop-mirror reflectivity')
res['loop']=dict(mean_loss_dB=float(-10*np.log10(Rl.mean())),amp=float(np.sqrt(Rl).mean()),sigma=0.03)
lam=np.linspace(1500,1600,4001)*1e-9;lB=1550e-9;ng=1.9;kg=1.0e4
for kL,c in zip([2,3,4],[C[0],C[2],C[1]]):
    L=kL/kg;db=2*pi*ng*(1/lam-1/lB);s=np.sqrt((kg+0j)**2-db**2)
    r=-1j*kg*np.sinh(s*L)/(s*np.cosh(s*L)+1j*db*np.sinh(s*L));Rb=abs(r)**2
    axs[1].plot(lam*1e9,Rb,color=c,label=f'$\\kappa_gL={kL}$, $L={L*1e6:.0f}\\,\\mu$m')
    ix=np.where(Rb>=0.5*Rb.max())[0];res[f'bragg_kL{kL}']=dict(R0=float(np.tanh(kL)**2),amp=float(np.tanh(kL)),L_um=L*1e6,Lp_um=float(np.tanh(kL)/(2*kg)*1e6),bw_nm=float((lam[ix[-1]]-lam[ix[0]])*1e9))
axs[1].axvspan(1549.99,1550.01,color='k',alpha=0.6);axs[1].set_xlim(1535,1565);axs[1].text(1552,1.12,'GMI line\n($\\approx$4 pm)',fontsize=6.5)
axs[1].set_xlabel('wavelength (nm)');axs[1].set_ylabel('Bragg $R$');axs[1].legend(loc='upper left',fontsize=6);axs[1].set_title('(b) Bragg-mirror reflectivity');axs[1].set_ylim(-0.02,1.45)
dl=np.linspace(-60,60,200);dk=0.0015*dl;axs[2].plot(dl,-10*np.log10(4*(0.5+dk)*(0.5-dk)),color=C[0],label='loop mirror')
axs[2].plot(dl,-10*np.log10(np.tanh(3)**2)+0*dl,color=C[2],label='Bragg, $\\kappa_gL=3$');axs[2].set_ylim(0,0.15);axs[2].set_xlabel('detuning (nm)');axs[2].set_ylabel('mirror loss (dB)');axs[2].legend(loc='upper center');axs[2].set_title('(c) Mirror loss vs wavelength')
fig.tight_layout();fig.savefig('f5.png',dpi=220);plt.close(fig)
# mirror table: S_max at rho_arm=0.99
def peakS(r,e=None):
    e=1-r;s=np.sqrt(e);best=None
    f=lambda p:-abs(Rf(p[0]+1e-7,p[1],r,r)-Rf(p[0]-1e-7,p[1],r,r))/2e-7
    for a in [(1.05,-1.2),(-1.05,1.2)]:
        o=minimize(f,[a[0]*s,a[1]*s],method='Nelder-Mead',options={'xatol':1e-11,'fatol':1e-13,'maxiter':4000})
        if best is None or o.fun<best.fun:best=o
    return -best.fun
rarm=0.99;tab={}
for name,rm in [('ideal',1.0),('loop (sigma_kappa=0.03, 0.03 dB wg+coupler)',res['loop']['amp']*10**(-0.03/20)),('Bragg kL=3',np.tanh(3)),('Bragg kL=4',np.tanh(4)),('Jackfruit rho_m=0.995',0.995)]:
    tab[name]=dict(rho_m=float(rm),loss_dB=float(-20*np.log10(rm)),Smax=float(peakS(rarm*rm)))
res['mirror_table']=tab
# ---------- Fig6 imperfections ----------
fig,axs=plt.subplots(1,3,figsize=(7.1,2.15))
eta=np.array([0,.05,.1,.2,.3]);Sm_=np.array([15.03,16.19,16.66,16.42,14.24]);Ss=np.array([0,1.18,1.53,2.84,4.18]);s1=np.array([0,1.2e-4,4.2e-4,1.93e-3,5.25e-3])
axs[0].errorbar(eta,Sm_,yerr=Ss,fmt='o-',color=C[0],ms=3,capsize=2,label='Monte Carlo, mean $\\pm$ std')
axs[0].plot(eta,[1/(8*(1-0.99*(1-v)))+0.26/np.sqrt(1-0.99*(1-v)) for v in s1],'s--',color=C[1],ms=3,label='effective-loss prediction')
axs[0].set_xlabel('coin error $\\eta$ (unitary)');axs[0].set_ylabel('peak slope $S_{\\max}$');axs[0].legend(loc='upper right',fontsize=6);axs[0].set_ylim(5,23);axs[0].set_title('(a) Peak slope vs coin error')
axt=axs[0].twinx();axt.plot(eta,s1,'^:',color=C[2],ms=3);axt.set_ylabel('$1-\\sigma_1(D)$ (dotted)',color=C[2]);axt.tick_params(labelsize=6)
dd=np.linspace(0,0.01,12);S_as=[peakS_ for peakS_ in []]
def peakS2(r1,r2,e=0.01):
    s=np.sqrt(e);best=None
    f=lambda p:-abs(Rf(p[0]+1e-7,p[1],r1,r2)-Rf(p[0]-1e-7,p[1],r1,r2))/2e-7
    for a in [(1.05,-1.2),(-1.05,1.2)]:
        o=minimize(f,[a[0]*s,a[1]*s],method='Nelder-Mead',options={'xatol':1e-11,'fatol':1e-13,'maxiter':4000})
        if best is None or o.fun<best.fun:best=o
    return -best.fun
for e0,c in [(0.01,C[0]),(0.02,C[1])]:
    dm=np.linspace(0,0.9*e0,10);axs[1].plot(dm/e0,[peakS2(1-e0+d,1-e0-d,e0) for d in dm],'o-',ms=3,color=c,label=f'$\\bar\\epsilon={e0}$')
    res[f'asym_{e0}']=[float(peakS2(1-e0+d,1-e0-d,e0)) for d in dm[[0,-1]]]
axs[1].set_xlabel('loss imbalance $(\\rho_1-\\rho_2)/2\\bar\\epsilon$');axs[1].set_ylabel('peak slope $S_{\\max}$');axs[1].legend();axs[1].set_title('(b) Loss imbalance between arms')
# visibility and leakage at phi2=pi/2 versus loss
rr=np.linspace(0.9,1.0,200)[:-1];Vis=[];Rmin=[]
phg=np.linspace(0,2*pi,20001)
for r in rr:
    R=Rf(phg,pi/2,r,r);Vis.append((R.max()-R.min())/(R.max()+R.min()));Rmin.append(R.min())
axs[2].semilogy(1-rr,Rmin,color=C[0],label='dark-fringe leakage $R_{min}$');axs[2].set_xlabel('round-trip loss $\\epsilon$');axs[2].set_ylabel('dark-fringe leakage $R_{\\min}$',color=C[0])
axv=axs[2].twinx();axv.plot(1-rr,Vis,color=C[1]);axv.set_ylabel('visibility $V$',color=C[1]);axv.tick_params(labelsize=6);axs[2].set_title('(c) Fringe quality, $\\varphi_2=\\pi/2$')
res['vis']=dict(eps002=float(Vis[np.argmin(abs(1-rr-0.02))]),Rmin002=float(Rmin[np.argmin(abs(1-rr-0.02))]))
fig.tight_layout();fig.savefig('f6.png',dpi=220);plt.close(fig)
# ---------- Fig7 application ----------
def Rt(f1,f2,rho):
    ta=tau(f1,f2,rho,rho);return abs(ta-1)**2/4,abs(ta+1)**2/4
def Fmat(p,rho,h=1e-6):
    f1,f2=p;R,T=Rt(f1,f2,rho)
    gR=np.array([Rt(f1+h,f2,rho)[0]-Rt(f1-h,f2,rho)[0],Rt(f1,f2+h,rho)[0]-Rt(f1,f2-h,rho)[0]])/(2*h)
    gT=np.array([Rt(f1+h,f2,rho)[1]-Rt(f1-h,f2,rho)[1],Rt(f1,f2+h,rho)[1]-Rt(f1,f2-h,rho)[1]])/(2*h)
    return np.outer(gR,gR)/R+np.outer(gT,gT)/T
rho=0.99
q1=np.array([-0.10160031,0.09100481]);q2=np.array([0.09100381,-0.10159917])
Fa,Fb=Fmat(q1,rho),Fmat(q2,rho);Ft=0.5*(Fa+Fb);Fs=Fmat(q1,rho)
Nph=1e6
def ell(F,N,ax,c,lab,ls='-'):
    cov=np.linalg.inv(F)/N;w,v=np.linalg.eigh(cov);t=np.linspace(0,2*pi,200)
    pts=(v@np.diag(np.sqrt(w))@np.vstack([np.cos(t),np.sin(t)]))*1e3
    ax.plot(pts[0],pts[1],color=c,label=lab,ls=ls)
fig,axs=plt.subplots(1,3,figsize=(7.1,2.3))
a2=lambda n:np.exp(-n*0.01005)  # rho^n amplitude
Fm1=Fmzi(1,0.01005);neqm=brentq(lambda n:Fmzi(n,0.01005)-0.5*0-Fb[0,0]*0-1.0*(Ft.trace()*0+0)-1.0*0- (4/ (np.trace(np.linalg.inv(Ft)))),1,111)
# MZI pair (N/2 each): per-phase F=F1/2 -> N Tr = 4/F1 ; GMI N Tr = Tr F_t^{-1}
trG=np.trace(np.linalg.inv(Ft));F1_eq=4/trG;neq2=brentq(lambda n:Fmzi(n,0.01005)-F1_eq,1,110)
nbest=minimize_scalar(lambda n:-Fmzi(n,0.01005),bounds=(1,300),method='bounded').x
ell(Ft,Nph,axs[0],C[0],'Grover-Michelson, 2 channels')
for n,c,ls,l in [(1,C[1],'--','MZI pair, $n=1$ (off scale)'),(neq2,C[2],'-','MZI pair, equal information'),(nbest,C[3],':','MZI pair, best length')]:
    ell(np.eye(2)*Fmzi(n,0.01005)/2,Nph,axs[0],c,l,ls)
axs[0].set_xlabel('error in $\\delta_1$ (mrad)');axs[0].set_ylabel('error in $\\delta_2$ (mrad)');axs[0].set_xlim(-0.25,0.25);axs[0].set_ylim(-0.25,0.25);axs[0].legend(loc='upper left',fontsize=5.8);axs[0].set_title('(a) $1\\sigma$ error ellipses, $N=10^6$')
axs[0].set_aspect('equal')
# panel b: eigen-structure single channel vs rho
rhos=[0.98,0.99,0.995];lam1=[];lam2=[]
for r in rhos:
    e=1-r;s=np.sqrt(e);Fq=Fmat(np.array([-1.0166*s,0.91*s*1.0]),r);w=np.linalg.eigvalsh(Fq);lam1.append(w[0]);lam2.append(w[1])
wid=np.arange(3);axs[1].bar(wid-0.18,lam2,0.36,color=C[0],label='$\\lambda_{\\max}$');axs[1].bar(wid+0.18,lam1,0.36,color=C[1],label='$\\lambda_{\\min}$ (from loss)');axs[1].set_yscale('log');axs[1].set_xticks(wid);axs[1].set_xticklabels(['0.98','0.99','0.995']);axs[1].set_xlabel('$\\rho$');axs[1].set_ylabel('eigenvalue of $F$');axs[1].legend(loc='upper left');axs[1].set_title('(b) Single-channel Fisher matrix')
res['eig']=dict(rho=rhos,lmax=[float(v) for v in lam2],lmin=[float(v) for v in lam1])
# panel c: bars of N*Tr(F^-1)
labs=['MZI pair\n$n=1$','GMI\n2 channels','MZI pair\nequal info','MZI pair\nbest $n$']
vals=[4/Fmzi(1,0.01005),trG,4/Fmzi(neq2,0.01005),4/Fmzi(nbest,0.01005)]
bars=axs[2].bar(range(4),vals,color=[C[1],C[0],C[2],C[3]]);axs[2].set_yscale('log');axs[2].set_xticks(range(4));axs[2].set_xticklabels(labs,fontsize=6.5);axs[2].set_ylabel('$N\\,\\mathrm{Tr}\\,F^{-1}$ (rad$^2$)');axs[2].set_title('(c) Total two-phase error')
foot=['2 arms','2 arms + coin',f'2$\\times${neq2:.0f} arms',f'2$\\times${nbest:.0f} arms']
for i,v in enumerate(vals):axs[2].text(i,v*1.3,f'{v:.4f}' if v<1 else f'{v:.2f}',ha='center',fontsize=5.5)
axs[2].set_ylim(5e-4,40)
res['app']=dict(trG=float(trG),eigs=[float(v) for v in np.linalg.eigvalsh(Ft)],mzi_n1=float(vals[0]),neq2=float(neq2),mzi_eq=float(vals[2]),nbest=float(nbest),mzi_best=float(vals[3]),q1=q1.tolist(),q2=q2.tolist(),
  F1_single=[float(v) for v in np.linalg.eigvalsh(Fa)],F_mzi_n1=float(Fmzi(1,0.01005)))
# lock width: FWHM of F along phi1 at optimum for rho .99
f1g=np.linspace(-0.3,0.3,60001);Fl=np.array([ (lambda R,T,Rp,Tp:( (Rp[0]-Rp[1])**2/R+(Tp[0]-Tp[1])**2/T))(*(lambda f:(Rt(f,0.0,rho)[0] if False else 0,0,0,0))(0)) for f in []]) if False else None
def Fs_phi1(f1,f2=0.0859,h=1e-6):
    R,T=Rt(f1,f2,rho);Rp=Rt(f1+h,f2,rho);Rm=Rt(f1-h,f2,rho);return ((Rp[0]-Rm[0])/(2*h))**2/R+((Rp[1]-Rm[1])/(2*h))**2/T
# use true optimum (phi1*,phi2*) for rho=.99 from earlier: (0.10502,-0.12408) is slope opt; find F opt
o=minimize(lambda p:-(lambda f1,f2:((Rt(f1+1e-6,f2,rho)[0]-Rt(f1-1e-6,f2,rho)[0])/2e-6)**2/Rt(f1,f2,rho)[0]+((Rt(f1+1e-6,f2,rho)[1]-Rt(f1-1e-6,f2,rho)[1])/2e-6)**2/Rt(f1,f2,rho)[1])(*p),[0.0816,-0.0859],method='Nelder-Mead',options={'xatol':1e-11,'fatol':1e-13})
fopt=o.x;res['Fopt_099']=dict(F=float(-o.fun),pt=fopt.tolist())
g=np.linspace(fopt[0]-0.08,fopt[0]+0.08,16001);Fv=np.array([Fs_phi1(v,fopt[1]) for v in g]);hw=g[Fv>=0.5*Fv.max()];res['lock_FWHM_rad']=float(hw[-1]-hw[0])
fig.tight_layout();fig.savefig('f7.png',dpi=220,bbox_inches='tight');plt.close(fig)
json.dump(res,open('results.json','w'),indent=1,default=float)
print(json.dumps(res,indent=1,default=float)[:6000])
