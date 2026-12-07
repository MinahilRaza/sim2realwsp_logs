HYPOTHESIS: The target corrupts the carton-position sensor with a constant world-frame bias b = (0.015, 0.015, 0) m plus about 3 mm white noise. The policy follows the perceived carton position, so it misplaces the hand and fails or delays the grasp. Fix B (saved) cancels the bias inside the first layer.

The one-step dynamics model fitted on training transitions predicts target transitions with zero mean residual on every joint and finger. The target residual std is about 1.5–2× larger, though. That could be a real dynamics change, or it could come from state-distribution shift: target "pre-grasp" windows include long periods of bumping or nudging the carton during failed grasps, which this contact-free model does not cover. To separate the two, I will repeat the comparison on the first 30 steps only. There the hand is still travelling through free space, far from the carton, so contact cannot affect the arm. Equal residuals there would mean unchanged arm and gripper dynamics. Larger target residuals even there would point to a second change. As a further check I will look at whether the larger residuals in the full window coincide with steps where the hand is close to the carton.

```python
def dyn_window(O, A, idx, t0, t1):
    X=[];Y=[]
    for e in idx:
        o=O[e]; a=A[e]; t=np.arange(t0,t1)
        X.append(np.c_[a[t], o[t,14:21], o[t,35:42], o[t,60:64]])
        Y.append(np.c_[o[t+1,14:21]-o[t,14:21], o[t+1,60:62]-o[t,60:62]])
    return np.concatenate(X), np.concatenate(Y)
Xa,Ya = dyn_window(tr['obs'], tr['actions'], range(100), 1, 30)
m2 = Ridge(alpha=1e-6).fit(Xa[::2],Ya[::2])
Xb,Yb = dyn_window(tgo, tga, range(20), 1, 30)
Xc,Yc = dyn_window(tr['obs'], tr['actions'], seeds, 1, 30)
print('first 30 steps: residual std train(held-out)', (Ya[1::2]-m2.predict(Xa[1::2])).std(0).round(5))
print('                residual std train(matched seeds)', (Yc-m2.predict(Xc)).std(0).round(5))
print('                residual std target', (Yb-m2.predict(Xb)).std(0).round(5))
print('                residual mean target', (Yb-m2.predict(Xb)).mean(0).round(5))
# full pre-grasp window: residual vs distance of hand to true carton
dists=[]; res=[]
for e in range(20):
    o=tgo[e]; a=tga[e]; g=np.where(tg['phases'][e][:,1])[0]; g=g[0] if len(g) else 499
    t=np.arange(0,max(g-3,1))
    X=np.c_[a[t], o[t,14:21], o[t,35:42], o[t,60:64]]; Y=np.c_[o[t+1,14:21]-o[t,14:21], o[t+1,60:62]-o[t,60:62]]
    res.append(np.abs(Y-m.predict(X)).max(1)); dists.append(np.linalg.norm(o[t,49:52]-true_pos[e],axis=1))
res=np.concatenate(res); dists=np.concatenate(dists)
for lo,hi in [(0,0.06),(0.06,0.1),(0.1,0.2),(0.2,1)]:
    s_=(dists>=lo)&(dists<hi); print(f'hand-carton dist {lo}-{hi}: n {s_.sum()} mean max|res| {res[s_].mean():.5f}')
```