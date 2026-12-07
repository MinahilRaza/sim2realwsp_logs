HYPOTHESIS: the target adds a constant (+1.5, +1.5, 0) cm world-frame bias plus σ≈3 mm Gaussian white noise to the carton-position observation; the policy reads the carton mainly through the gripper-frame milk_to_eef_pos, so the hand descends ~2 cm off the true carton, knocks or pushes it, and the grasp fails or comes too late.

The late-episode comparisons are consistent with a constant bias but are noisy because they involve few episodes and grasps made under biased perception. A cleaner test of time-constancy is to look for a drift in the observed position while the carton is physically at rest for a long period late in a target episode (after being knocked, it lies still): if the bias were time-varying, the smoothed reading would show a trend; a constant bias plus white noise gives a flat line with ~3 mm scatter. I'll fit linear trends over long stationary windows in the failure episodes and compare their slopes to the noise-only expectation.

```python
def trend(x):  # slope per 100 steps and residual std
    t=np.arange(len(x)); p=np.polyfit(t,x,1); return p[0]*100, np.std(x-np.polyval(p,t))
for i,s in enumerate(idx):
    if lab_tg.label[i]=='failure':
        seg = Otg[i,250:500,7:10]
        # is the carton at rest? use velocity proxy: eef far from carton & no grasp
        far = np.linalg.norm(Otg[i,250:500,7:10]-Otg[i,250:500,49:52],axis=1).min()
        sl = [trend(seg[:,k]) for k in range(3)]
        print(f'seed {s:2d} steps 250-500: slope/100steps (mm) x {sl[0][0]*1000:+.2f} y {sl[1][0]*1000:+.2f} z {sl[2][0]*1000:+.2f} | resid std (mm) {sl[0][1]*1000:.1f} {sl[1][1]*1000:.1f} {sl[2][1]*1000:.1f} | min hand-carton dist {far:.3f} grasp? {ph_tg[i,250:500,1].any()}')
```