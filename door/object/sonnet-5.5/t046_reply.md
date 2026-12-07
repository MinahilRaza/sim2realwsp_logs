HYPOTHESIS: The target changes the contact physics between the gripper and the handle or latch, and some of the policy's own readouts then drift into a region where it pushes weakly. The fingers read as less open (0.015-0.019 vs 0.034), the gripper command rises to about +0.14, and the eef sits 4 cm from the handle instead of 2 cm.

Replacing the finger-position inputs (60-61) by the training contact-phase mean restores a3 and a5 almost completely (a3 0.755 vs 0.76 in training, a5 0.50 vs 0.54). But the same replacement costs 0.13 mean action change on training steps overall, because finger readings also mark the reach phase, so a constant replacement is too blunt. The handle-to-eef shift restores mostly a1. Before choosing between an input fix and an output-gain fix, I want to know what physically changes first. I'll find, for each matched episode, the first step at which any observation differs between target and training, and see which observation fields differ at that step and just after it. I'll also test whether finger position is simply a lagged function of the policy's own gripper command, which would show it carries no information about the world.

```python
import numpy as np, pandas as pd
names_by_slice = {k:(v.start,v.stop) for k,v in OBS_FIELDS.items()}
def field_of(i):
    for k,(a,b) in names_by_slice.items():
        if a<=i<b: return f'{k}[{i-a}]'
rows=[]
for e in range(20):
    dif = np.abs(O_tg[e]-O_tr[e])
    scale = np.maximum(np.abs(O_tr[e]).std(0), 1e-6)
    anyd = (dif/scale > 1e-4).any(1)
    t0e = int(np.argmax(anyd)) if anyd.any() else -1
    # fields differing at t0e and t0e+1
    f0 = [field_of(i) for i in np.where(dif[t0e]/scale>1e-4)[0]][:8]
    f1 = [field_of(i) for i in np.where(dif[min(t0e+1,499)]/scale>1e-3)[0]][:8]
    rows.append(dict(ep=e, t0=t0e, f_at_t0=f0, f_t0p1=f1,
                     d_h2e=np.linalg.norm(O_tr[e,t0e,10:13]), grip_cmd_prev=A_tr[e,max(t0e-1,0),7], hq_t0=O_tr[e,t0e,13]))
dfi = pd.DataFrame(rows)
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',90)
print(dfi.round(3).to_string())
# is finger position a function of own gripper command history? fit simple lag model on TR, test on TG
def lagfit(O, A):
    f0 = O[...,60]; cmd = A[...,7]
    x = np.stack([f0[:,1:-1], np.clip(cmd[:,1:-1],-1,1), f0[:,:-2]],-1).reshape(-1,3)
    y = f0[:,2:].reshape(-1)
    return x, y
xr,yr = lagfit(O_tr,A_tr); xg,yg = lagfit(O_tg,A_tg)
coef,_,_,_ = np.linalg.lstsq(np.c_[xr[:,:2],np.ones(len(xr))], yr, rcond=None)
pr = np.c_[xr[:,:2],np.ones(len(xr))]@coef; pg = np.c_[xg[:,:2],np.ones(len(xg))]@coef
print('finger next-step model coef', coef.round(4), ' R2 TR', 1-np.var(yr-pr)/np.var(yr), ' R2 TG(using TR coef)', 1-np.var(yg-pg)/np.var(yg))
print('resid std TR', np.std(yr-pr).round(5), ' TG', np.std(yg-pg).round(5))
```