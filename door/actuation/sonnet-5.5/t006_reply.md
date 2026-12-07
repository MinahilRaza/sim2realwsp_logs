HYPOTHESIS: the target applies the policy's actions late (an action delay of about 2 steps, with possibly slower or weaker arm response), so the policy acts on stale commands and the handle/door manipulation degrades.

Both environments give reward[t] = f(obs[t+1]) exactly, so the observations are not delayed relative to the true state; the lag is on the action side. The target arm stays still for two steps, and then ramps up more slowly and to a lower steady-state speed than in training (about -0.0061 rad per step against -0.0079 for a constant -1 command). To pin down the structure, I'll fit a simple data model dq_{t+1} = α·dq_t + β·a_{t-k} per joint, in both environments, for delays k=0..4 and look at which k fits best. This is a model of the data, not of the policy weights.

```python
def fit_delay(O, A, joint, k, T0=0, T1=120):
    q = O[:,:,jp][:,:,joint]
    dq = q[:,1:]-q[:,:-1]          # dq[t] = q_{t+1}-q_t
    rows=[]; ys=[]
    for t in range(max(T0,k+1), T1):
        x1 = dq[:,t-1]            # dq_t  (previous displacement)
        x2 = A[:,t-k,joint]*0.05
        rows.append(np.stack([x1,x2],1)); ys.append(dq[:,t])
    X = np.concatenate(rows); y=np.concatenate(ys)
    coef, res, *_ = np.linalg.lstsq(X,y,rcond=None)
    pred = X@coef
    r2 = 1-((y-pred)**2).sum()/((y-y.mean())**2).sum()
    return coef, r2
for j in [0,1,2,3]:
    print('joint',j)
    for nm,(O,A) in [('train',(O_tr,A_tr)),('target',(O_tg,A_tg))]:
        for k in range(0,5):
            c,r2 = fit_delay(O,A,j,k)
            print(f'  {nm} delay {k}: alpha={c[0]:.3f} beta={c[1]:.3f} R2={r2:.4f}')
```