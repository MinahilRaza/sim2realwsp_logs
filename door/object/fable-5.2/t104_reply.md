HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 103 shows the edit's constants are properties of the robot and task geometry and not of particular episodes. Recomputing the joint matrix and bump vector from half of the episodes changes them by under 1% (0.019 on a scale of 3.14, and 0.0009 on a scale of 0.115), and the realised shift on the held-out half differs by at most 0.14 mm in every phase.

There is one geometric step I have not checked in the door-normal direction. After the door-side finger passes around the tip, the hand slides in along the lever, and the lever (30 mm thick) has to thread between the two fingers, whose gap is only about 35 mm. Run 102 showed the edit places the hand on average 3.2 mm closer to the door than ideal in the approach (up to 7.3 mm). If the outer finger had little clearance in front of the lever in training, that offset could make it strike the lever's end face instead of sliding past.

So this run measures, at the moment each finger starts to overlap the lever along its length, the clearance of the door-side finger behind the lever's back face and of the outer finger in front of its front face, for the training successes and as predicted under V10 with the per-state shift. If the predicted clearances remain positive, or no worse than training's own, threading is unaffected. If the outer finger's clearance goes clearly negative where training's is positive, the approach-phase normal offset needs correcting.

```python
HW = 10.5; LEV_HALF_Y = 15.0
rows = []
for k, i in enumerate(succ_tr):
    f1, f2, xdir, A_ = finger_tracks(TR, i); o = TR['obs'][i]
    r0 = cs.loc[i]
    if not np.isfinite(r0.t): continue
    t0_ = int(r0.t)
    hw = np.abs(xdir[:, 0]) * HW
    inner = (f1[:, 0] * 1e3 - hw)                              # inner (axis-side) edge of the fingers along the lever, mm from site
    # training: first time after the crossing that the finger starts to overlap the long lever (tip +25)
    cand = np.where((np.arange(500) >= t0_) & (inner < 25.0))[0]
    if len(cand) == 0: continue
    ta = int(cand[0])
    s = shift10(i) * 1e3
    # predicted target: first time after crossing that the shifted finger starts to overlap the short lever (tip -20)
    cand2 = np.where((np.arange(500) >= t0_) & (inner + s[:, 0] < -20.0))[0]
    tb = int(cand2[0]) if len(cand2) else ta
    rows.append(dict(ep=int(i), t_cross=t0_, t_ov_train=ta, t_ov_pred=tb, gap=(o[ta, 60] - o[ta, 61]) * 1e3,
                     f1_back_train=f1[ta, 1] * 1e3 - LEV_HALF_Y, f2_front_train=-LEV_HALF_Y - f2[ta, 1] * 1e3,
                     f1_back_pred=f1[tb, 1] * 1e3 + s[tb, 1] - LEV_HALF_Y, f2_front_pred=-LEV_HALF_Y - (f2[tb, 1] * 1e3 + s[tb, 1]),
                     sy_at=s[tb, 1], sz_at=s[tb, 2], sx_at=s[tb, 0], q_at=o[tb, 13], f1z_train=f1[ta, 2] * 1e3, f1z_pred=f1[tb, 2] * 1e3 + s[tb, 2]))
Tm = pd.DataFrame(rows)
print('n episodes', len(Tm), '| time from crossing to overlap start: train median %d steps, predicted %d steps' % ((Tm.t_ov_train - Tm.t_cross).median(), (Tm.t_ov_pred - Tm.t_cross).median()))
print(Tm[['gap', 'f1_back_train', 'f2_front_train', 'f1_back_pred', 'f2_front_pred', 'sy_at', 'sx_at', 'sz_at', 'q_at', 'f1z_train', 'f1z_pred']].describe().loc[['mean', 'std', 'min', '25%', '50%', '75%', 'max']].round(1).to_string())
for c in ('f1_back_train', 'f2_front_train', 'f1_back_pred', 'f2_front_pred'):
    print('%-15s: frac < 0: %.2f | frac < -2: %.2f | frac < -4: %.2f | 5%% quantile %.1f' % (c, (Tm[c] < 0).mean(), (Tm[c] < -2).mean(), (Tm[c] < -4).mean(), Tm[c].quantile(0.05)))
# same quantities a few steps later (finger fully alongside the lever), training only: is the outer finger normally in contact with the front face?
late = []
for k, i in enumerate(succ_tr):
    f1, f2, xdir, A_ = finger_tracks(TR, i); o = TR['obs'][i]
    mk = (o[:, 13] > 0.15) & (o[:, 13] < 0.7) & (o[:, 6] < 0.02)
    if mk.sum(): late.append(dict(f1_back=f1[mk, 1].mean() * 1e3 - LEV_HALF_Y, f2_front=-LEV_HALF_Y - f2[mk, 1].mean() * 1e3, gap=(o[mk, 60] - o[mk, 61]).mean() * 1e3))
print('training, early turn (q 0.15-0.7):'); print(pd.DataFrame(late).describe().loc[['mean', 'std', 'min', '50%', 'max']].round(1).to_string())
```