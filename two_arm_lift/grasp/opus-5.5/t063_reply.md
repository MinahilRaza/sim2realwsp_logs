HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 61 explains the variable lead, and it exposes a flaw in F1g.
- **Two kinds of approach.** In long-lead (hover) episodes, robot0's grip site sits about 2.2 cm above the handle and descends slowly (0.7 mm/step) before the final close. In normal episodes it descends at 3.1 mm/step through the lead window.
- **Why the constant offset fails.** Both kinds cross the shifted threshold at a similar height, so the offset triggers 20-40 steps early in hover cases (target success seeds 1 and 6, about 21% of episodes). In steep-ramp cases it gives only 2-4 steps of lead.
- **The failing episodes are steep-ramp cases.** Most env-caused failures (seeds 65, 73, 79, 56) are of this kind and need about 7 steps of lead.

The correct anticipation is a roughly constant time lead: close about 7 steps before the policy itself would. I will look for h1 units that already encode this timing. Within near-handle pre-onset states I will correlate every h1 unit with the time remaining until the original close onset (capped at 30) and with robot0's eef descent speed. I will also print the activation of the best units in hover versus fast-descent windows.

A velocity-aware gate is feasible if some units carry "close soon" or descent speed well (|corr| > 0.6) and separate the two situations.

```python
# pre-onset near states with time-to-onset tau
on=base_tr['onset']; E,T=100,500
tau=np.full((E,T),np.nan); vz=np.full((E,T),np.nan)
for e in range(E):
    if on[e]<0: continue
    tau[e,:on[e]]=on[e]-np.arange(on[e])
    vz[e,1:]=np.diff(obs_tr[e,:,56])*1000
nearpre=(~np.isnan(tau))&(d0of(obs_tr)<0.06)&(np.arange(T)[None,:]>=1)
Hn=h1_tr.reshape(E,T,256)[nearpre]; taun=np.minimum(tau[nearpre],30); vzn=vz[nearpre]
# vz uses the step before (eef displacement from t-1 to t) -> observable through joint velocities at t
ct=np.array([np.corrcoef(Hn[:,j],taun)[0,1] for j in range(256)]); cv=np.array([np.corrcoef(Hn[:,j],vzn)[0,1] for j in range(256)])
pa7n=base_tr['pa'][...,7][nearpre]
print('corr(a7 pre-activation, tau):', np.corrcoef(pa7n,taun)[0,1].round(3), ' corr(a7, vz):', np.corrcoef(pa7n,vzn)[0,1].round(3))
print('top units vs tau:', [(int(j), round(float(ct[j]),3)) for j in np.argsort(-np.abs(ct))[:8]])
print('top units vs vz :', [(int(j), round(float(cv[j]),3)) for j in np.argsort(-np.abs(cv))[:8]])
# hover vs fast windows: hover = lead>10 episodes, states with tau in (8, 25]; fast = normal-lead episodes, tau in (0,7]
hov=np.zeros((E,T),bool); fst=np.zeros((E,T),bool); fst_far=np.zeros((E,T),bool)
for e in range(E):
    if on[e]<0 or on_g[e]<0: continue
    if lead[e]>10: hov[e,max(on[e]-25,0):on[e]-8]=True
    elif lead[e]>=2: fst[e,on[e]-7:on[e]]=True; fst_far[e,max(on[e]-20,0):on[e]-8]=True
H3=h1_tr.reshape(E,T,256)
for j in list(np.argsort(-np.abs(ct))[:5])+list(np.argsort(-np.abs(cv))[:3]):
    print(f'unit {j:3d}: hover(tau 8-25) {H3[hov][:,j].mean():+.2f}  fast-desc(tau 1-7) {H3[fst][:,j].mean():+.2f}  normal-eps tau 8-20 {H3[fst_far][:,j].mean():+.2f}  hold {H[hold_all][:,j].mean():+.2f}  closed-nothing {H3[(~pre_tr_m)&(gap(obs_tr)<0.01)&(~ph_tr[...,2])][:,j].mean():+.2f}')
print('mean vz mm/step: hover', np.nanmean(vz[hov]).round(2), ' fast', np.nanmean(vz[fst]).round(2), ' normal far', np.nanmean(vz[fst_far]).round(2))
```