HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50, critically damped) plus about 2 steps of action latency. The latency turns the policy's strong velocity/acceleration feedback into a lightly damped oscillation, and the halved stiffness halves the push and orientation-holding torque behind each action, so on harder door placements the hand tilts and the turn stalls before the latch.

The anticipation test came out negative. Feeding the policy a velocity-based 2-step-ahead prediction makes the target fast mode worse: turn 0.96/1.04 for τ = 0.1 s, and unstable at about 1.09 with the acceleration term. Prediction from velocity effectively adds derivative gain, and derivative gain is exactly what the delayed loop cannot tolerate. So the latency-side component should reduce the policy's velocity/acceleration feedback, not add lead.

The strength component (gain about 2 on joints 0–3 and 5) still needs data evidence that more commanded torque actually turns the handle faster. Next I fit a simple data model of handle turning rate on the applied joint drive kp·clip(a), applied with a 2-step delay in target and none in training.

- If one set of coefficients fits both environments, effective torque is the right currency and its coefficients show which joints drive the turn.
- I will then predict turning rate at the recorded target turn states for the original policy and the candidate edits.
- A predicted rate near training's (about 0.014 rad/step) for the edit, versus about 0.009 for the original, would support the gain component. A pooled model that fits poorly would weaken it.

```python
def turn_design(O, A, eps, kp, d, lo=0.3, hi=1.1, h=3):
    X=[]; y=[]
    for e in eps:
        hq = O[e,:,13]
        for t in range(d+1, 500-h):
            if lo < hq[t] < hi:
                aa = np.clip(A[e, t-d], -1, 1)[:7]
                X.append(kp*aa); y.append((hq[t+h]-hq[t])/h)
    return np.array(X), np.array(y)
Xtr, ytr = turn_design(O_tr, A_tr, [e for e in range(100) if S_tr[e]], 45, 0)
Xtg, ytg = turn_design(O_tg, A_tg, [e for e in range(20) if e!=9], 25, 2)
def fit(X, y):
    Xa = np.c_[X, np.ones(len(X))]; c, *_ = np.linalg.lstsq(Xa, y, rcond=None)
    return c, 1 - ((y - Xa@c)**2).sum()/((y-y.mean())**2).sum()
ctr, r2tr = fit(Xtr, ytr); ctg, r2tg = fit(Xtg, ytg)
Xp = np.r_[Xtr, Xtg]; yp = np.r_[ytr, ytg]; cp, r2p = fit(Xp, yp)
np.set_printoptions(precision=5, suppress=True)
print('mean turn rate train', ytr.mean().round(4), 'target', ytg.mean().round(4))
print('train fit R2', round(r2tr,3), 'coef x1e3', np.round(ctr[:7]*1e3,3), 'icpt', round(ctr[7],4))
print('targ  fit R2', round(r2tg,3), 'coef x1e3', np.round(ctg[:7]*1e3,3), 'icpt', round(ctg[7],4))
print('pooled R2', round(r2p,3), 'coef x1e3', np.round(cp[:7]*1e3,3), 'icpt', round(cp[7],4))
Xa = lambda X: np.c_[X, np.ones(len(X))]
print('pooled model: R2 on train part', round(1-((ytr-Xa(Xtr)@cp)**2).sum()/((ytr-ytr.mean())**2).sum(),3),
      ' on target part', round(1-((ytg-Xa(Xtg)@cp)**2).sum()/((ytg-ytg.mean())**2).sum(),3))
print('pooled model mean pred: train', (Xa(Xtr)@cp).mean().round(4), ' target', (Xa(Xtg)@cp).mean().round(4))
# predicted rate at recorded target turn states for candidates (open-loop: same states, edited actions, kp=25)
for name, Wd in [('orig', CANDS['orig']), ('k=sqrt2+vel.5', CANDS['k=sqrt2+vel.5']), ('k=2(j0-3,5)+vel.5', CANDS['k=2(j0-3,5)+vel.5']),
                 ('k=2+vel.5', CANDS['k=2+vel.5']), ('vel.5', CANDS['vel.5'])]:
    a = np.clip(raw_act(Wd, TS), -1, 1)[:, :7]
    print(f'{name:20s} pred rate pooled {(Xa(25*a)@cp).mean():.4f}  target-fit {(Xa(25*a)@ctg).mean():.4f}')
a_tr_turn = np.clip(raw_act(Wo, np.concatenate([O_tr[e][(O_tr[e,:,13]>0.3)&(O_tr[e,:,13]<1.1)] for e in range(100) if S_tr[e]])),-1,1)[:,:7]
print('orig policy on train states, kp=45 (pooled)', (Xa(45*a_tr_turn)@cp).mean().round(4))
```