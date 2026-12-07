HYPOTHESIS: The mapping from action channels to joints differs in the target environment (sign flips or a permutation on some joints, for example joints 0, 2, 4, 6, whose own-action response is about zero or negative there), so the policy's commands for those joints act wrongly and it compensates with larger, often saturated actions.

The per-joint regression shows joints 1 and 3 respond to their own action much as in training (slopes 0.0047 vs 0.0051 and 0.0047 vs 0.0042). Joints 0, 2, 4 and 6 have lost their response: slopes -0.0003, -0.0014, 0.0002 and 0.0003, against positive slopes in training. Actions on joints 4 and 6 are also saturated far more often in the target (24% and 21% vs about 1-3%), consistent with the policy fighting a joint that does not obey. A sign flip or channel permutation would produce exactly this. I'll fit a full cross-regression of each joint's displacement on all 7 action channels, plus the previous displacement to absorb the impedance dynamics, in both environments. A permuted or negated mapping matrix in the target would confirm this; uniformly smaller coefficients would point to a gain change instead.

```python
def cross_map(d, eps):
    Xs=[];Ys=[]
    for e in eps:
        q = d['obs'][e][:, 10:17]; a = d['actions'][e][:, :7]
        dq = q[1:] - q[:-1]          # dq[t] = q[t+1]-q[t]
        # predict dq[t] from a[t] and dq[t-1]
        Xs.append(np.c_[a[1:-1], dq[:-1], np.ones(len(dq)-1)]); Ys.append(dq[1:])
    X=np.concatenate(Xs); Y=np.concatenate(Ys)
    B,*_ = np.linalg.lstsq(X, Y, rcond=None)
    pred = X@B
    r2 = 1-((Y-pred)**2).sum(0)/((Y-Y.mean(0))**2).sum(0)
    return B, r2
np.set_printoptions(suppress=True, linewidth=200)
Btr, r2tr = cross_map(tr, range(100))
Btg, r2tg = cross_map(tg, range(20))
print('TRAIN action->dq (rows action k, cols joint j) x1000'); print((Btr[:7]*1000).round(2)); print('r2', r2tr.round(3))
print('TARGET action->dq x1000'); print((Btg[:7]*1000).round(2)); print('r2', r2tg.round(3))
print('prev dq coefs diag train', np.diag(Btr[7:14]).round(3), 'target', np.diag(Btg[7:14]).round(3))
```