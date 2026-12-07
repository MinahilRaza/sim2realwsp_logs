HYPOTHESIS: The target environment applies each arm action about 2 control steps late, with a weaker or more sluggish response (applied ≈ 0.7× a_{t-2}), while observations are current. The policy's feedback is therefore stale and under-powered.

Inverting the training plant gives a clean kernel in training (≈1.0 at lag 0, sum ≈1). In the target the estimated applied action is ≈0.65–0.73 × a_{t-2}, with lags 0–1 ≈ 0 for joints 0, 1, 4 and 5. That is a 2-step delay plus a gain or dynamics change. The training plant fits an ideal critically damped kp=50 joint servo (theory predicts dq = 0.0025·a + 0.70·v·dt; fitted 0.0024, 0.70). The target fit with a 2-step delay (0.0012, 0.80) matches the same theory with kp≈25. So two candidate descriptions remain: (a) delay + kp≈25, or (b) delay + scaled action. I'll fit both dq and dv against a_{t-2} and v in the target and compare them with closed-form predictions for kp∈{50, 35, 25} and for "kp=50 with a scaled action". The pattern of the dv coefficients (velocity decay vs action gain) separates the two. I'll also check gripper response latency, since the failures involve the gripper opening.

```python
def theory(kp,scale=1.0,T=0.05):
    w=np.sqrt(kp); E=np.exp(-w*T)
    # e0=-0.05*scale*a
    # dq = e(T)-e0 ; e(T)=E*(e0*(1+wT)+v0*T)
    dq_a = -0.05*scale*(E*(1+w*T)-1); dq_v=E*T/0.05
    # v(T)=E*(v0*(1-wT) - w^2 T e0)
    dv_a = E*w*w*T*0.05*scale; dv_v = E*(1-w*T)-1
    return np.round([dq_a,dq_v,dv_a,dv_v],4)
for kp in [50,35,25,20]: print('kp',kp,theory(kp))
print('kp50 scale0.7',theory(50,0.7))
def fit_full(D,d,j,t0=8,t1=60):
    O=D['obs'][:20]; Aa=shift(D['actions'][:20],d)
    v=O[:,t0:t1,35+j]; a=Aa[:,t0:t1,j]; dq=O[:,t0+1:t1+1,14+j]-O[:,t0:t1,14+j]; dv=O[:,t0+1:t1+1,35+j]-v
    X=np.stack([a.ravel(),v.ravel()],1)
    cq=np.linalg.lstsq(X,dq.ravel(),rcond=None)[0]; cv=np.linalg.lstsq(X,dv.ravel(),rcond=None)[0]
    r2v=1-((dv.ravel()-X@cv)**2).sum()/((dv-dv.mean())**2).sum()
    return np.round([cq[0],cq[1]/0.05*0.05,cv[0],cv[1],r2v],4)
for j in J:
    print(j,'train d0',fit_full(tr,0,j),' target d2',fit_full(tg,2,j), ' target d1',fit_full(tg,1,j),' target d3',fit_full(tg,3,j))
# gripper latency: finger qvel vs gripper action lags
for name,D in [('train',tr),('target',tg)]:
    g=D['obs'][:20,:,62]; a7=D['actions'][:20,:,7]
    cc=[np.corrcoef(a7[:,10:400].ravel(), g[:,10+k+1:400+k+1].ravel())[0,1] for k in range(5)]
    print(name,'corr(a7_t, finger qvel_{t+1+k})',np.round(cc,3))
```