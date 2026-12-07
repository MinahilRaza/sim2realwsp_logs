HYPOTHESIS: The network's lift trigger is mainly a "robot0 fingers have stopped" detector on the finger-velocity input plus arm/time cues; the half-speed target gripper makes slowly closing fingers read as stopped, so robot0 lifts before the fingers close on the handle; amplifying the perceived robot0 finger velocity recalibrates the detector, but the same input also serves as an early-approach "clock" for arm joint 2, so the amplification should be confined to the hidden units that implement the stop detector.

The uniform k=2.5 edit has a real side effect: during the fast finger opening (steps 3-10) the edited target policy reverses robot0's joint-2 action (−0.4…−0.8 vs training +0.45…+0.8 ± 0.2-0.5), an integrated deviation of −0.41 rad (natural spread 0.19 rad) — beyond the training range of this early motion. The network evidently uses the opening velocity as a clock for the initial arm motion. I now measure, per hidden unit, (L_i) how much scaling only that unit's qvel weights raises the target pre-contact joint-1 sum (less premature lift) and (A_i) how much it perturbs the integrated early robot0 joint motion, to see whether the two functions are carried by different units. If a subset gives most of L with little A, I will scale only those units (same input-reading edit, restricted to the responsible units) and compare it with the uniform edit on both metrics.

```python
# target pre-contact windows and early-approach windows
pre_idx=[]; 
for j in range(20):
    c=int(T_tg.close0[j]); ct=contact_step(tg['obs'],j,T_tg)
    if c>=0 and ct>0 and ct-c>6: pre_idx.append((j,c+6,ct))
def precontact_j1_mean(Wd):
    return np.mean([act(Wd,tg['obs'][j][a:b])[:,1].sum() for j,a,b in pre_idx])
def early_dev(Wd, base):
    A=act(Wd,tg['obs'][:,1:14].reshape(-1,119)).reshape(20,13,16)
    return 0.05*(A-base)[:,:,:7].sum(1)   # [20,7] rad
base_early=act(W,tg['obs'][:,1:14].reshape(-1,119)).reshape(20,13,16)
L0=precontact_j1_mean(W); print('orig target pre-contact j1 sum mean', round(L0,3))
res=[]; k=3.0
for i in range(256):
    Wd={n: W[n].copy() for n in NAMES}
    for jc in cols:
        Wd['b0'][i]+=W['W0'][i,jc]*(k-1)*mu[jc]/np.sqrt(var[jc]+eps); Wd['W0'][i,jc]=k*W['W0'][i,jc]
    L=precontact_j1_mean(Wd)-L0; dv=early_dev(Wd,base_early)
    res.append(dict(unit=i, L=L, A_j2=dv[:,2].mean(), A_abs=np.abs(dv).mean(), weff=W['W0'][i,67]-W['W0'][i,68]))
R=pd.DataFrame(res); R['ratio']=R.L/(R.A_abs+1e-3)
print('sum L over units', R.L.sum().round(2), '; uniform k=3 L:', (precontact_j1_mean(edit_qvel(3.0))-L0).round(2))
print('sum A_j2', R.A_j2.sum().round(3), '; uniform k=3 A_j2:', early_dev(edit_qvel(3.0),base_early)[:,2].mean().round(3))
print(R.sort_values('L',ascending=False).head(30).round(3).to_string())
print('units with most early-approach effect:'); print(R.sort_values('A_abs',ascending=False).head(10).round(3).to_string())
```