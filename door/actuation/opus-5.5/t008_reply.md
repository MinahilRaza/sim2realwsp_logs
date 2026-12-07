HYPOTHESIS: The target environment delays (and possibly filters) the actions by about 2 control steps, while observations are current. The policy's commands therefore take effect ~100 ms late, slowing reaching/turning and destabilizing the turn/pull phase.

The last run failed only on an indexing bug: with 7 lags and t0=5, the slice t0-6 went negative. I'll rerun the same analysis starting at t0=8. The plan is unchanged: fit the training plant per joint, invert it on target data to estimate the applied action u_t, and regress u_t on the commanded action history. A spike at lag 2 with sum ≈1 means a pure delay. A spread kernel means filtering, and a sum below 1 means reduced gain.

```python
kern={}
for j in J:
    cq,cv=plant_fit(tr,20,j,8,60)
    t0,t1=8,60; K=7
    def est_u(D):
        O=D['obs'][:20]; v=O[:,t0:t1,35+j]; dq=O[:,t0+1:t1+1,14+j]-O[:,t0:t1,14+j]; dv=O[:,t0+1:t1+1,35+j]-v
        return (cq[0]*(dq-cq[1]*v)+cv[0]*(dv-cv[1]*v))/(cq[0]**2+cv[0]**2)
    for name,D in [('train',tr),('target',tg)]:
        u=est_u(D)
        X=np.stack([D['actions'][:20,t0-k:t1-k,j].ravel() for k in range(K)],1)
        c,_,_,_=np.linalg.lstsq(X,u.ravel(),rcond=None)
        r2=1-((u.ravel()-X@c)**2).sum()/((u.ravel()-u.mean())**2).sum()
        kern[(name,j)]=np.r_[c,c.sum(),r2]
print(pd.DataFrame(kern,index=[f'lag{k}' for k in range(K)]+['sum','r2']).T.round(3))
```