HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The training data rules out a force limit in the sampled range: episodes with a smaller hand radius turn the handle faster (rate scales as r^-1.6, correlation -0.77), and the turning rate does not fall as the handle angle grows (13-16 mrad/step from 0.1 to 1.1 rad). So pushing closer to the latch axis is not expected to stall the handle, although r = 0.07 m is an extrapolation beyond the sampled 0.108-0.141 m. The training geometry also sets the shift: successful training turns have the hand 13-45 mm inside the lever tip, the one training failure that touched the handle was 4 mm beyond the tip, and the target successes are the innermost cases; a 45 mm shift reproduces the training geometry relative to the short tip. The remaining weakness of V1 is a systematic placement error of about 7 mm upward in the approach, which I believe comes from second-order kinematics: a constant joint map built from Jacobians at the habitual pose is applied over a finite 45 mm displacement. I will rebuild the joint map from Jacobians evaluated at the midpoint between the habitual and the displaced configuration (same averaging weights as V1) and compare placement errors with V1 and V2 by phase. If the midpoint map brings approach errors to about 1-2 mm without hurting the turn phase, I adopt it.

```python
print(src(self_consistent)[:3000]); print('----')
print("qb in globals:", 'qb' in globals(), "| CG keys:", list(CG.keys()))
Jpinv_b = np.linalg.pinv(J6b)[:, :, :3]
print("Jpb == pinv(J6b)[:,:,:3]:", np.abs(Jpinv_b - Jpb).max())
print("Ob phases: handle q range", Ob[:, 13].min(), Ob[:, 13].max(), "hinge max", Ob[:, 6].max(), "| lb = lever dir? check unit:", np.linalg.norm(lb, axis=1)[:3])
# check weights used for V1
qh = Ob[:, 13]
wc_ = np.cos(qh) ** 2; ws_ = np.sin(qh) ** 2
Axy_t = (Jpb[:, :, :2] * wc_[:, None, None]).sum(0) / wc_.sum(); Az_t = (Jpb[:, :, 2] * ws_[:, None]).sum(0) / ws_.sum()
print("V1 reconstruction diff:", np.abs(np.c_[Axy_t, Az_t] - A_v1).max())
Qxy_t = (Ob[:, 14:21] * wc_[:, None]).sum(0) / wc_.sum(); Qz_t = (Ob[:, 14:21] * ws_[:, None]).sum(0) / ws_.sum()
print("Qxy1 diff", np.abs(Qxy_t - Qxy1).max(), "Qz1 diff", np.abs(Qz_t - Qz1).max())
```