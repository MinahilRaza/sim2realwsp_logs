HYPOTHESIS: The target environment delays actions by ~2 steps and roughly halves the joint servo stiffness. The weaker, delayed servo lets contact forces push the arm off its intended posture during the handle turn, and in the drifted posture the policy itself stops pushing with joint 1 (a1 ≈ 0.02 at the stall vs 0.99 in training at the same stage). The handle never clears the latch.

During the turn, training and target actions are similar in sign and saturation (a1 saturated ~85% in both), but the turn takes ~89 steps in target successes vs ~57 in training. That fits a speed cap at saturated commands, ≈0.64–0.73× as fast. At the stall, failures command a1 ≈ 0.02 with a2, a3 saturated: the policy's own posture feedback has switched off the main pushing joint. Before designing the fix I'll pin down the plant change quantitatively, since the right gain-compensation factor depends on it. First, check that the step duration is unchanged (dq vs the trapezoid of observed velocities). Then fit a delayed second-order servo model (delay d, kp, kd) to target free-space data with scipy, as a data model only, and compare with training (expect kp≈50, kd≈14 there). A fit giving d=2, kp≈25, kd≈10 would confirm "delay + halved stiffness, still critically damped".

```python
from scipy.optimize import least_squares
def step_pred(kp,kd,v0,a,T=0.05,scale=0.05):
    # exact solution of e'' = -kp e - kd e', e0=-scale*a, e'0=v0, over T
    A=np.array([[0,1],[-kp,-kd]]); 
    from scipy.linalg import expm
    Phi=expm(A*T)
    e0=-scale*a
    eT=Phi[0,0]*e0+Phi[0,1]*v0; vT=Phi[1,0]*e0+Phi[1,1]*v0
    return eT-e0, vT-v0
def collect(D,d,t0=8,t1=60):
    Aa=shift(D['actions'][:20],d); O=D['obs'][:20]
    V=[];Aa_=[];DQ=[];DV=[]
    for j in [0,1,4,5]:
        V.append(O[:,t0:t1,35+j].ravel()); Aa_.append(Aa[:,t0:t1,j].ravel())
        DQ.append((O[:,t0+1:t1+1,14+j]-O[:,t0:t1,14+j]).ravel()); DV.append((O[:,t0+1:t1+1,35+j]-O[:,t0:t1,35+j]).ravel())
    return [np.concatenate(x) for x in (V,Aa_,DQ,DV)]
def fit_kpkd(D,d):
    V,Aa_,DQ,DV=collect(D,d)
    def res(p):
        kp,kd=p; dq,dv=step_pred(kp,kd,V,Aa_)
        return np.r_[(dq-DQ)/DQ.std(),(dv-DV)/DV.std()]
    r=least_squares(res,[50,14],bounds=([1,0.1],[500,100]))
    return r.x, (r.fun**2).mean()
# step duration check: dq vs dt*(v_t+v_{t+1})/2
for name,D in [('train',tr),('target',tg)]:
    O=D['obs'][:20]; dq=(O[:,1:,14:21]-O[:,:-1,14:21]).ravel(); vm=((O[:,1:,35:42]+O[:,:-1,35:42])/2).ravel()
    print(name,'dt est', (vm@dq)/(vm@vm))
print('train d0',fit_kpkd(tr,0))
for d in [1,2,3]: print('target d',d,fit_kpkd(tg,d))
```