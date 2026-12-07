HYPOTHESIS: The target environment delays (and possibly filters) the actions by about 2 control steps, while observations are current. The policy's commands therefore take effect ~100 ms late, which slows reaching and turning and destabilizes the turn/pull phase.

The recorded rewards and success flags match the state in obs[t+1] exactly in both environments, so observations are not delayed: the latency is on the action side. With a 2-step shift, the refitted action coefficient is still about half the training value and velocity persistence is higher. So the transformation may be more than a pure integer delay (e.g. a fractional delay, a delay plus smoothing, or a delay plus reduced gain). To pin this down without assuming its form, I'll fit the training plant model per joint (dq and dv as linear functions of v_t and the applied action). I'll invert it on target data to estimate the action actually applied, u_t, at every step, then regress u_t on the recent history of commanded actions a_{t-k}. A kernel like [0,0,1,0,...] means a pure 2-step delay. A spread kernel means filtering, and a sum below 1 means reduced gain.

```python
def plant_fit(D,E,j,t0=5,t1=60):
    O=D['obs'];Aa=D['actions']
    v=O[:E,t0:t1,35+j]; a=Aa[:E,t0:t1,j]
    dq=O[:E,t0+1:t1+1,14+j]-O[:E,t0:t1,14+j]; dv=O[:E,t0+1:t1+1,35+j]-v
    X=np.stack([a.ravel(),v.ravel()],1)
    cq,_,_,_=np.linalg.lstsq(X,dq.ravel(),rcond=None); cv,_,_,_=np.linalg.lstsq(X,dv.ravel(),rcond=None)
    return cq,cv
kern={}
for j in J:
    cq,cv=plant_fit(tr,20,j)
    # invert on target using both equations jointly (least squares per sample)
    O=tg['obs'][:20]; t0,t1=5,60
    v=O[:,t0:t1,35+j]; dq=O[:,t0+1:t1+1,14+j]-O[:,t0:t1,14+j]; dv=O[:,t0+1:t1+1,35+j]-v
    rq=dq-cq[1]*v; rv=dv-cv[1]*v
    u=(cq[0]*rq + cv[0]*rv)/(cq[0]**2+cv[0]**2)  # LS estimate of applied action
    K=7
    X=np.stack([tg['actions'][:20,t0-k:t1-k,j].ravel() for k in range(K)],1)
    c,_,_,_=np.linalg.lstsq(X,u.ravel(),rcond=None)
    r2=1-((u.ravel()-X@c)**2).sum()/((u.ravel()-u.mean())**2).sum()
    kern[j]=np.r_[c,c.sum(),r2]
    # sanity: same on train
    O2=tr['obs'][:20]; v2=O2[:,t0:t1,35+j]; dq2=O2[:,t0+1:t1+1,14+j]-O2[:,t0:t1,14+j]; dv2=O2[:,t0+1:t1+1,35+j]-v2
    u2=(cq[0]*(dq2-cq[1]*v2)+cv[0]*(dv2-cv[1]*v2))/(cq[0]**2+cv[0]**2)
    X2=np.stack([tr['actions'][:20,t0-k:t1-k,j].ravel() for k in range(K)],1)
    c2,_,_,_=np.linalg.lstsq(X2,u2.ravel(),rcond=None)
    print(j,'train kernel',c2.round(3))
print(pd.DataFrame(kern,index=[f'lag{k}' for k in range(7)]+['sum','r2']).T.round(3))
```