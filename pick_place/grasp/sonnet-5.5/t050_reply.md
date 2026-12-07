HYPOTHESIS: The target gripper's command slews about 4x more slowly. Closing from open is a slow linear ramp (≈0.0024 m/step vs the train's fast ~6-step close), and opening from a held grasp has a dead time of about 14 steps before the fingers move (train ≈2–3 steps). The policy's fixed arm–gripper timing therefore fails at grasp (the arm leaves before the fingers close) and at release (the arm sweeps the still-held carton out of the compartment).

Run 49 changes the picture for release. In target seeds 4 and 17 the gap stays at 0.038–0.040 with zero finger velocity for about 14 steps after the open command. This is a dead time, not just slow motion. It fits an integrating gripper command that must first ramp from "fully closed" back to the contact position at a ~4x lower rate. During this dead time the finger-velocity inputs are 0, so the velocity rescaling cannot help at release (the counterfactual ×2.5 changed nothing). In training the arm keeps moving at ~1 cm/step through the release, which is harmless when the fingers open within 2–3 steps. Before designing a release-side fix I need to know how often release goes wrong. I will check every target episode that reached carry: where the carton is at the open command, where it is when the fingers actually start opening, and where it lands, compared with the matched training episodes. If release is fragile in most target episodes (landings near the compartment edge), a release fix is essential. If only fast, high carries overshoot, the grasp-side fix dominates.

```python
def release_info(d,e):
    t=first_open_after_carry(d,e)
    if t is None: return None
    g=d['obs'][e,:,60]-d['obs'][e,:,61]; mp=d['obs'][e,:,7:10]
    # actual release: first step after t where gap increased by >0.003 from gap at t
    k=t
    while k<499 and g[k]<g[t]+0.003: k+=1
    return t,k,mp[t],mp[min(k,499)],mp[-1]
print('compartment x[-0.095,0.10] y[0.035,0.28]')
for nm,d in [('TG',tg),('TR',tr)]:
    for s in tg['seed']:
        e=int(np.where(d['seed']==s)[0][0]); r=release_info(d,e)
        if r is None: continue
        t,k,m0,m1,mf=r
        print(f"{nm} s{s:2d} succ{int(d['success'][e])} open@{t} release@{k} (+{k-t}) milk@open({m0[0]:+.3f},{m0[1]:+.3f},{m0[2]:.3f}) @rel({m1[0]:+.3f},{m1[1]:+.3f},{m1[2]:.3f}) final({mf[0]:+.3f},{mf[1]:+.3f},{mf[2]:.3f})")
```