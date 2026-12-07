HYPOTHESIS: The target controller is weaker and delayed (kp ≈ 20 vs 50, 2-step action delay), so the arm runs at ~0.72× speed; the policy reads joint velocity as a progress/phase cue, so in the target it mis-times the grasp (fingers pre-close too early, toppling or missing the carton) and, to a lesser degree, releases early along the carry arc.

The robustness checks are clean: the edit lowers the close duty cycle only in the approach phase (target 0.385→0.319 overall, 0.52→0.23 on clean descent states), leaves grasp/lift holding intact (0.966→0.973), increases holding during the short carry phase (later release), and creates essentially no hold→open flips (0.1% of target held states, 0.6% of training ones); 64% of the joint-command change in the target falls in the approach phase where the matched-neighbour test showed it moves commands toward the training-intended ones. Two loose ends remain before finalising: the large early-step action change in training (max |Δa| 1.3 in the first 3 steps, where training velocities ramp instantly to full speed while target velocities stay small) — I want to confirm this is a saturation flip in the training env only and that rescaled target velocities never exceed the training range; and target ep9, where the carton was held for 244 steps without lifting — I want to confirm it is downstream of the botched approach (carton displaced toward the bin wall) rather than a lift-phase weakness. I will check both now.

```python
# 1) early-step change in training: which step/joint, and the velocity magnitudes
d = np.abs(a_tr_e[:,:3]-a_tr_o[:,:3]); e,t,j = np.unravel_index(d.argmax(), d.shape)
print(f'train max early change ep{e} t={t} joint{j}: orig {a_tr_o[e,t,j]:+.2f} edit {a_tr_e[e,t,j]:+.2f}; |v| at t: {np.abs(tr["obs"][e,t,35:42]).max():.3f} rad/s')
print('train mean |da| at steps 0,1,2,3,5,10:', [np.abs(a_tr_e[:,t,:7]-a_tr_o[:,t,:7]).mean().round(3) for t in [0,1,2,3,5,10]])
print('target mean |da| at steps 0,1,2,3,5,10:', [np.abs(a_tg_e[:,t,:7]-a_tg_o[:,t,:7]).mean().round(3) for t in [0,1,2,3,5,10]])
# range check: rescaled target velocities vs training range (normalised units)
vt = (tg['obs'][:,:,35:42]-mu[35:42])/sd[35:42]*1.3889; vtr = (tr['obs'][:,:,35:42]-mu[35:42])/sd[35:42]
print('normalised |v| 99.9th pct: train', np.percentile(np.abs(vtr),99.9,axis=(0,1)).round(2), '\n                 target*1.39', np.percentile(np.abs(vt),99.9,axis=(0,1)).round(2))
print('fraction of target*1.39 velocity entries beyond the training per-joint max:', (np.abs(vt)>np.abs(vtr).max(axis=(0,1))).mean().round(5))
# 2) target ep9 timeline
o = tg['obs'][9]; ph = tg['phases'][9]
print('\nep9: carton xy at t=0', o[0,7:9].round(3), ' at grasp (121)', o[121,7:9].round(3), ' at t=300', o[300,7:9].round(3), ' tilt at 121: %.1f deg'%np.degrees(np.arccos(1-2*(o[121,10]**2+o[121,11]**2))))
for t in [60,70,80,90,100,110,121,130,150,200,300,499]:
    print(f'  t={t:3d} dz={o[t,51]-o[t,9]:+.3f} dxy={np.linalg.norm(o[t,49:51]-o[t,7:9]):.3f} milk z={o[t,9]:.3f} eef z={o[t,51]:.3f} gripq={o[t,60]:.3f} a7={a_tg_o[9,t,7]:+.2f} grasp={int(ph[t,1])} tilt={np.degrees(np.arccos(np.clip(1-2*(o[t,10]**2+o[t,11]**2),-1,1))):5.1f}')
```