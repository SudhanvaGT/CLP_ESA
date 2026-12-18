from core import *
rng=np.random.default_rng(1)
# test 1: matrix vs paper closed form
mx=0
for _ in range(200):
    f1,f2=rng.uniform(0,2*np.pi,2)
    S=smat(f1,f2); r,t=paper_rt(f1,f2)
    mx=max(mx,abs(S[0,0]-r),abs(S[1,0]-t))
print("matrix vs paper eq7-8 (amp):",mx)
# test 2: tau form with loss
mx=0;mx2=0
for _ in range(200):
    f1,f2=rng.uniform(0,2*np.pi,2); r1,r2=rng.uniform(.9,1,2)
    S=smat(f1,f2,r1,r2); ta=tau(f1,f2,r1,r2)
    mx=max(mx,abs(S[0,0]-(ta-1)/2),abs(S[1,0]-(ta+1)/2))
    # theta
    th=rng.uniform(0,6)
    S=smat(f1,f2,r1,r2,Gth(th)); ta=tau(f1,f2,r1,r2,th)
    mx2=max(mx2,abs(S[0,0]-(ta-1)/2),abs(S[1,0]-(ta+1)/2))
print("tau closed form theta=0 lossy:",mx," theta general:",mx2)
