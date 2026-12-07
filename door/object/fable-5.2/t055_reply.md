HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

Along the self-consistent trajectory the true hand is rotated by at most about 1 degree (mean 0.3-1.0, maximum 1.7) relative to the habitual hand for all three variants, so orientation is not the issue; the larger mismatch in the exact-displacement test comes from 1-2 degree differences in redundant joint posture, which is a different but equally valid arm configuration for the same hand pose. I therefore take V4 as the candidate: it has the smallest approach placement error (44 mm inward, +2 to +3 mm normal, +5 mm up) and good hold behaviour. Now I test it on real target-environment observations, which is the offline check that should show the fix works: on the recorded target states the edited policy should (a) command hand motion inward along the lever, toward the latch axis, wherever the original policy sat at the lever tip, with a magnitude consistent with a 45 mm set-point change, (b) leave the motion perpendicular to the lever and the gripper command roughly unchanged, and (c) behave sensibly at the very first steps. I will print commanded Cartesian motion in lever coordinates and gripper commands for original and edited policy by phase on all 20 target episodes, plus the same on training states.

```python
def frames_all(D):
    n = D['obs'].shape[0]; R_ = np.stack([handle_frames(D, i) for i in range(n)])        # (n,500,3,3) handle frame -> world
    return R_[..., 0], R_[..., 1], R_[..., 2]
lT, nT, uT = frames_all(TG); lR, nR, uR = frames_all(TR)
print("check lR vs LEV:", np.abs(lR - LEV).max(), " nR vs NRM:", np.abs(nR - NRM).max())
def cmd_local(Wd, O, l, n, u):
    tw, a = twist_net(Wd, O)
    v = tw[:, :3]
    return np.stack([(v * l).sum(1), (v * n).sum(1), (v * u).sum(1)], 1) * 1000, a
OT = obs_tg.reshape(-1, 64).astype(np.float64); lTf = lT.reshape(-1, 3); nTf = nT.reshape(-1, 3); uTf = uT.reshape(-1, 3)
v0T, a0T = cmd_local(Worig, OT, lTf, nTf, uTf); v4T, a4T = cmd_local(W_V4, OT, lTf, nTf, uTf)
dT = np.linalg.norm(OT[:, 10:13], axis=1); qT = OT[:, 13]; hT = OT[:, 6]; tT = np.tile(np.arange(500), 20)
xT = loc_tg.reshape(-1, 3)
phT = {'t=0..3': tT < 4, 'reach d>0.10': (dT > 0.10) & (np.abs(qT) < 0.02) & (tT >= 4), 'near approach (0.02<d<0.10,|q|<0.02)': (dT > 0.02) & (dT < 0.10) & (np.abs(qT) < 0.02),
       'early turn 0.02<q<0.3': (qT > 0.02) & (qT < 0.3) & (hT < 0.03) & (tT < 200), 'turn 0.3<q<1.1 (t<200)': (qT > 0.3) & (qT < 1.1) & (hT < 0.05) & (tT < 200),
       'after slip (t>250, h<0.05)': (tT > 250) & (hT < 0.05), 'door open h>0.3': hT > 0.3, 'partly open 0.05<h<0.3': (hT > 0.05) & (hT < 0.3)}
print("TARGET recorded states: commanded hand motion (mm/step) in lever frame [along lever(+ = outward), door normal, handle-up], gripper; hand x = along-lever pos rel. site (mm)")
for k_, mk in phT.items():
    if mk.sum() == 0: continue
    print(f"  {k_:38s} n={mk.sum():5d} hand x={xT[mk,0].mean()*1e3:6.1f} | orig v=({v0T[mk,0].mean():+5.1f},{v0T[mk,1].mean():+5.1f},{v0T[mk,2].mean():+5.1f}) grip {a0T[mk,7].mean():+.2f} | V4 v=({v4T[mk,0].mean():+5.1f},{v4T[mk,1].mean():+5.1f},{v4T[mk,2].mean():+5.1f}) grip {a4T[mk,7].mean():+.2f} | frac V4 along-cmd < orig: {(v4T[mk,0] < v0T[mk,0]).mean():.2f}")
# dose-response on target states: V4 along-lever command vs hand along-lever position (should cross zero near x = train_x - 45)
mk = phT['turn 0.3<q<1.1 (t<200)'] | phT['early turn 0.02<q<0.3'] | phT['near approach (0.02<d<0.10,|q|<0.02)']
for lo_, hi_ in [(-0.03, -0.015), (-0.015, -0.005), (-0.005, 0.005), (0.005, 0.015), (0.015, 0.03), (0.03, 0.06)]:
    m2 = mk & (xT[:, 0] > lo_) & (xT[:, 0] < hi_)
    if m2.sum() > 10: print(f"    hand x in [{lo_*1e3:+.0f},{hi_*1e3:+.0f}) mm n={m2.sum():4d}: orig along-cmd {v0T[m2,0].mean():+5.1f}  V4 along-cmd {v4T[m2,0].mean():+5.1f} mm/step")
```