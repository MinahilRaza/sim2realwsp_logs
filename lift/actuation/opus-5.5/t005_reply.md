HYPOTHESIS: Actuation in the target environment is sluggish (a lower effective controller gain kp, or an action delay), so the same action produces a smaller, later joint response, and the policy's movements are delayed and undershoot.

The cross-map shows no permutation: the target's diagonal is still the dominant direct effect. But the immediate effect of an action is 2-5x smaller than in training (for example joint 1: 0.55 vs 1.67, joint 3: 0.70 vs 2.23 ×1e-3 rad per unit action), and velocity persists more from step to step (0.77-1.0 vs 0.64-0.83). That pattern fits either a softer controller (lower kp, hence lower kd and slower convergence) or a latency, where the action takes effect a step or more later. These need different fixes: lower gain calls for scaling actions up, latency calls for anticipation. To tell them apart I'll regress each joint's displacement on its own action at lags 0, 1, 2 and 3 plus the previous displacement. Significant weight on lagged actions with near-zero lag-0 weight would indicate a delay. A smaller lag-0 response with the same lag structure as training would indicate reduced gain.

```python
def lag_fit(d, eps, nl=4):
    out=[]
    for j in range(7):
        Xs=[];Ys=[]
        for e in eps:
            q = d['obs'][e][:, 10:17]; a = d['actions'][e][:, j]
            dq = q[1:, j]-q[:-1, j]  # dq[t]
            T = len(dq)
            rows=[]
            for t in range(nl, T):
                rows.append([a[t-l] for l in range(nl)] + [dq[t-1], dq[t-2], 1.0])
            Xs.append(np.array(rows)); Ys.append(dq[nl:])
        X=np.concatenate(Xs); Y=np.concatenate(Ys)
        B,*_=np.linalg.lstsq(X,Y,rcond=None)
        r2=1-((Y-X@B)**2).sum()/((Y-Y.mean())**2).sum()
        out.append(np.r_[B[:nl]*1000, B[nl:nl+2], r2])
    cols=[f'a_lag{l}x1e3' for l in range(nl)]+['dq_t-1','dq_t-2','r2']
    return pd.DataFrame(out, columns=cols)
print('TRAIN'); print(lag_fit(tr, range(100)).round(3))
print('TARGET'); print(lag_fit(tg, range(20)).round(3))
```