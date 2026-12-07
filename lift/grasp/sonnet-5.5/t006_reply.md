HYPOTHESIS: the target differs in load or contact dynamics during the lift (heavier cube, different friction, or an external force on the arm). The arm then responds differently to the same joint commands, and the policy compensates with different average actions (joint 1 mean action -0.084 vs -0.032).

In the held phase the target policy outputs systematically different mean actions on joints 1, 3 and 5. That points to a different effective disturbance or load. To measure it, I'll regress joint velocity change on the commanded action and velocity using free-space training steps (before contact, where train and target are identical). Then I'll check the residual per joint in the held phase for training vs target. A non-zero target-minus-train residual on specific joints would reveal the added load.

```python
def build(O, A, t0, t1):
    v = O[:,:,31:38]
    X_a = A[:,t0:t1,:7]; X_v = v[:,t0:t1]
    y = (v[:,t0+1:t1+1]-v[:,t0:t1])/0.05
    return X_a, X_v, y
# free space training: steps 5..70
coefs = []
for j in range(7):
    Xa, Xv, y = build(tr['obs'], tr['actions'], 5, 70)
    X = np.stack([Xa[:,:,j].ravel(), Xv[:,:,j].ravel(), np.ones(Xa[:,:,j].size)],1)
    c, *_ = np.linalg.lstsq(X, y[:,:,j].ravel(), rcond=None)
    pred = X@c
    coefs.append(c)
    print(j, 'coef a, v, const', c.round(3), 'R2', 1-((y[:,:,j].ravel()-pred)**2).sum()/((y[:,:,j].ravel()-y[:,:,j].mean())**2).sum())
coefs = np.array(coefs)
def resid(O, A, t0, t1, mask=None):
    Xa, Xv, y = build(O, A, t0, t1)
    pred = coefs[:,0]*Xa + coefs[:,1]*Xv + coefs[:,2]
    return y-pred
# held phase: steps 150..499 with is_success
for name, d, n in [('train all', tr, 100), ('target', tg, 20)]:
    O_, A_ = d['obs'], d['actions']
    res = resid(O_, A_, 150, 499)
    m = d['is_success'][:,150:499]
    print(name, 'held-phase resid mean per joint', res[m].mean(0).round(3), 'std', res[m].std(0).round(3), 'n', m.sum())
# same eps only (first 20 train)
res = resid(O_tr, A_tr, 150, 499); m = tr['is_success'][:20,150:499]
print('train first20 held resid mean', res[m].mean(0).round(3))
# free-space residual in target vs train, steps 5..70
for name, O_, A_ in [('train', O_tr, A_tr), ('target', O_tg, A_tg)]:
    r = resid(O_, A_, 5, 70); print(name, 'free-space resid mean', r.reshape(-1,7).mean(0).round(3), 'std', r.reshape(-1,7).std(0).round(3))
```