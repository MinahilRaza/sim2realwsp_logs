HYPOTHESIS: the network uses joint_acc as a fast proxy for its own most recent arm command, but in the target the acceleration signal is weaker (softer arm) and arrives 2–3 steps late (delay), so this input pathway misreports what the arm is doing. This is on top of the plain 2-step delay in the control loop.

Setting joint_acc to its mean changes actions by 0.2–0.4 in training but only 0.07–0.1 in the target, so the target acceleration signal is much smaller or less informative. First I'll quantify the acceleration signal: its scale and its relation to the lagged action in each environment (acc[t] on a[t-k]), and how the actions respond to acc, measured by finite-difference counterfactual forward passes.

```python
acc_tr=O_tr[:,:,38:45]; acc_tg=O_tg[:,:,38:45]
print("acc std per joint train", acc_tr[:,5:].std((0,1)).round(2), "target", acc_tg[:,5:].std((0,1)).round(2))
print("obs_mean acc", mu[38:45].round(2), "obs sd acc", sd[38:45].round(2))
# lagged regression of acc[t] on a[t-k] (k=0..5), pooled over joints, plus own-state terms ignored
def acc_lag(acc,A,K=6,t0=8):
    ts=np.arange(t0,500); out=[]
    for j in (0,2,4,5,6):
        X=np.stack([A[:,ts-k,j] for k in range(K)],-1).reshape(-1,K); y=acc[:,ts,j].reshape(-1)
        c=np.linalg.lstsq(X,y,rcond=None)[0]; r2=1-((y-X@c)**2).sum()/((y-y.mean())**2).sum(); out.append((c,r2))
    return np.mean([o[0] for o in out],0), np.mean([o[1] for o in out])
print("acc[t] ~ a[t-k], train :", [x.round(2) if hasattr(x,'round') else round(x,3) for x in acc_lag(acc_tr,A_tr)])
print("acc[t] ~ a[t-k], target:", [x.round(2) if hasattr(x,'round') else round(x,3) for x in acc_lag(acc_tg,A_tg)])
# finite-difference sensitivity of action to acc (diag block), in normalised units, at train and target states
def fd_sens(obs, sl, h=0.5):
    S=np.zeros((7,8))
    for j in range(7):
        o_p=obs.copy(); o_m=obs.copy(); o_p[:,sl.start+j]+=h*sd[sl.start+j]; o_m[:,sl.start+j]-=h*sd[sl.start+j]
        S[j]=((act(Wd,o_p)-act(Wd,o_m))/(2*h)).mean(0)
    return S
print("d action / d acc_j (per unit normalised acc) rows=acc joint j, cols=action dims; train obs:"); print(fd_sens(Otr_s,OBS_FIELDS['joint_acc']).round(2))
print("target obs:"); print(fd_sens(Otg_s,OBS_FIELDS['joint_acc']).round(2))
```