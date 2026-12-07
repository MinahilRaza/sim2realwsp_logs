HYPOTHESIS: The target environment applies actions with a delay of about 2 control steps (about 100 ms): joint motion at step t responds to a[t-2] rather than a[t], so the reactive policy overshoots and oscillates, approaches slowly, and holds the cube less well.

The lag regression gives a clear result. In training, joint displacement responds immediately to the current action (lag-0 coefficient about 2.5e-3 for every joint). In the target, the lag-0 and lag-1 coefficients are about 0 for all 7 joints, and the response first appears at lag 2 (about 1.2-1.65e-3). So actuation is delayed by about 2 steps, not weakened, and the delay applies uniformly across joints. Because the lag window was truncated, I'll refit with lags 0-7. A pure delay would reproduce the training coefficient pattern (+2.5 at lag d, about -1.4 at lag d+2) shifted to d = 2. I'll also check whether the gripper command a[7] is delayed by the same amount, using the finger-position response.

```python
def lag_fit2(d, eps, nl=8, ar=2):
    out=[]
    for j in range(7):
        Xs=[];Ys=[]
        for e in eps:
            q = d['obs'][e][:, 10:17]; a = d['actions'][e][:, j]
            dq = q[1:, j]-q[:-1, j]
            rows=[]
            for t in range(nl, len(dq)):
                rows.append([a[t-l] for l in range(nl)] + [dq[t-k] for k in range(1,ar+1)] + [1.0])
            Xs.append(np.array(rows)); Ys.append(dq[nl:])
        X=np.concatenate(Xs); Y=np.concatenate(Ys)
        B,*_=np.linalg.lstsq(X,Y,rcond=None)
        r2=1-((Y-X@B)**2).sum()/((Y-Y.mean())**2).sum()
        out.append(np.r_[B[:nl]*1000, B[nl:nl+ar], r2])
    cols=[f'L{l}' for l in range(nl)]+[f'dq-{k}' for k in range(1,ar+1)]+['r2']
    return pd.DataFrame(out, columns=cols)
print('TRAIN'); print(lag_fit2(tr, range(100)).round(3))
print('TARGET'); print(lag_fit2(tg, range(20)).round(3))
# gripper: finger opening (q0 - q1) response to a7
def grip_lag(d, eps, nl=6):
    Xs=[];Ys=[]
    for e in eps:
        g = d['obs'][e][:, 56]-d['obs'][e][:, 57]; a=d['actions'][e][:,7]
        dg = g[1:]-g[:-1]
        rows=[[a[t-l] for l in range(nl)]+[dg[t-1],1.0] for t in range(nl,len(dg))]
        Xs.append(np.array(rows)); Ys.append(dg[nl:])
    X=np.concatenate(Xs); Y=np.concatenate(Ys)
    B,*_=np.linalg.lstsq(X,Y,rcond=None)
    return (B*1000).round(3)
print('gripper lag coefs x1e3 train', grip_lag(tr, range(100)))
print('gripper lag coefs x1e3 target', grip_lag(tg, range(20)))
```