HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The reweighted vertical columns change little where it counts: V5 improves the turn phase (42 mm inward, 3 mm normal error) but puts the hand 10-13 mm off vertically during pull and hold, and V6 is nearly identical to V4. Predicted crossing clearance is the same for all (1.1/2.0/5.6 mm with the tip at -20 mm, matching training), and hook overlap differs by only 0.5-2 mm. I keep V4, which has the best hold-phase fidelity and the simplest rule. One part of the edit I have not rechecked since the restart is the shift vector itself, which the first layer computes linearly from door position, handle position, hinge angle and handle angle (L4, c4). I will measure its error against the exact 45 mm vector along the lever on every training and target state, split into along-lever, door-normal and vertical components, by phase and by door yaw. Errors along the lever change the shift size and errors along the normal push the hand toward or away from the door, so both should stay within a few millimetres over the whole range of door placements, including the door-open states.

```python
def shift_error(O, l, n, u, Lm=L4, cm=c4):
    d_est = O @ Lm.T + cm                      # network-side estimate of Delta (should be -0.045 * lever direction)
    e = d_est + 0.045 * l
    return np.stack([(e * l).sum(1), (e * n).sum(1), (e * u).sum(1)], 1) * 1e3, np.linalg.norm(d_est, axis=1) * 1e3
def phase_masks(O, t):
    d = np.linalg.norm(O[:, 10:13], axis=1); q = O[:, 13]; h = O[:, 6]
    return {'approach (|q|<0.02,h<0.02)': (np.abs(q) < 0.02) & (h < 0.02), 'turn 0.02<q<1.13,h<0.05': (q > 0.02) & (q < 1.13) & (h < 0.05), 'release q>1.13,h<0.05': (q >= 1.13) & (h < 0.05),
            'pull 0.05<h<0.3': (h >= 0.05) & (h < 0.3), 'hold h>0.3': h >= 0.3, 'q<-0.02': q < -0.02, 'partly open & handle released (h>0.05,q<1.0)': (h > 0.05) & (q < 1.0)}
for nm_, O_, l_, n_, u_, neps in [('TRAIN', O_trn_all, lR.reshape(-1, 3), nR.reshape(-1, 3), uR.reshape(-1, 3), 100), ('TARGET', OT, lTf, nTf, uTf, 20)]:
    e_, mag = shift_error(O_, l_, n_, u_); t_ = np.tile(np.arange(500), neps)
    print(nm_, " shift-vector error (mm): mean along / normal / up | 95th pct |err| | max |err| | mean magnitude")
    for k_, mk in phase_masks(O_, t_).items():
        if mk.sum() < 5: continue
        en = np.linalg.norm(e_[mk], axis=1)
        print(f"   {k_:46s} n={mk.sum():6d} | {e_[mk,0].mean():+5.1f} {e_[mk,1].mean():+5.1f} {e_[mk,2].mean():+5.1f} | sd {e_[mk,0].std():4.1f} {e_[mk,1].std():4.1f} {e_[mk,2].std():4.1f} | 95% {np.percentile(en,95):4.1f} | max {en.max():5.1f} | mag {mag[mk].mean():5.1f}")
# dependence on door yaw in the approach (per-episode value at t=0)
e0, mag0 = shift_error(obs_trn[:, 0].astype(np.float64), lR[:, 0], nR[:, 0], uR[:, 0])
order = np.argsort(yaw_ep)
print("approach error vs door yaw (train, t=0): yaw quintile means -> along, normal (mm)")
for k_ in range(5):
    ii = order[k_ * 20:(k_ + 1) * 20]; print(f"   yaw {yaw_ep[ii].mean():+.3f} rad: along {e0[ii,0].mean():+5.2f} normal {e0[ii,1].mean():+5.2f} up {e0[ii,2].mean():+5.2f} | max |err| {np.linalg.norm(e0[ii],axis=1).max():.2f}")
print("yaw range in train:", yaw_ep.min().round(3), yaw_ep.max().round(3), "| target eps yaw:", np.round(np.sort(np.arctan2(lT[:, 0, 1], lT[:, 0, 0]) - np.median(np.arctan2(LEV[:, 0, 1], LEV[:, 0, 0]))), 3))
```