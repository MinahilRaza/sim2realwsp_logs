HYPOTHESIS: The target environment delays actions by 2 control steps (b0 ≈ 0, b2 ≈ 0.047 in target vs b0 ≈ 0.085 in training), and possibly also weakens the immediate action gain; this makes the policy's high-gain feedback loop oscillate at about 1.5 Hz.

Run 43 confirms the delay structure. In target the next joint velocity depends on a[t−2] (b2 ≈ 0.045–0.048) and not at all on a[t] or a[t−1]. In training it depends immediately on a[t] (b0 ≈ 0.085). The first-response coefficient in target is only about half the training one, so the target may differ in action gain or filtering too, not just a pure shift. The single-lag-plus-dq regressions are hard to compare directly, so next I fit a richer ARX (4 velocity lags, 6 action lags) per joint in each environment. I then simulate step responses of joint velocity and position to a constant unit action. If target equals a 2-step-shifted training response with the same steady-state velocity, it is a pure delay. If the target steady state or rise shape differs (e.g. about half), there is also a gain or filtering change, which would argue for a different kind of compensation.

```python
def arx2(D, idxs, na=4, nb=6):
    models=[]
    for j in range(7):
        X=[];Y=[]
        for e in idxs:
            o=D['obs'][e]; a=D['actions'][e]
            v=o[:,F['joint_vel']][:,j]
            for t in range(8,499):
                X.append([v[t-i] for i in range(na)]+[a[t-L,j] for L in range(nb)]); Y.append(v[t+1])
        X=np.array(X);Y=np.array(Y)
        c,*_=np.linalg.lstsq(X,Y,rcond=None)
        r2=1-((Y-X@c)**2).sum()/((Y-Y.mean())**2).sum()
        models.append((c[:na],c[na:],r2))
    return models
def step_resp(m, T=30):
    al,be,_=m; na=len(al); nb=len(be)
    v=np.zeros(T+10); a=np.ones(T+10); a[:10]=0
    for t in range(10,T+9):
        v[t+1]=sum(al[i]*v[t-i] for i in range(na))+sum(be[L]*a[t-L] for L in range(nb))
    return v[10:]
mtr=arx2(tr,range(100)); mtg=arx2(tg,range(20))
for j in range(7):
    s1=step_resp(mtr[j]); s2=step_resp(mtg[j])
    print(f"joint {j} R2 tr {mtr[j][2]:.4f} tg {mtg[j][2]:.4f}")
    print("  train v:", np.round(s1[:12],3), "ss", round(s1[-1],3), " pos(20 steps)", round(s1[:20].sum()*0.05,4))
    print("  targ  v:", np.round(s2[:12],3), "ss", round(s2[-1],3), " pos(20 steps)", round(s2[:20].sum()*0.05,4))
```