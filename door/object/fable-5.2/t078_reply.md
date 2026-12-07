HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

This run exposed a side effect of the saved V4 edit at the start of an episode. The gripper starts half open (42 mm), the original policy closes it during the reach and reopens it at the crossing, but on the early recorded states the edited policy commands the gripper open (-0.3 to -0.9), because it sees the hand 45 mm further out along the lever than it is. So under V4 the first 20-30 steps run from a virtual state outside the training distribution (45% of episodes start beyond the training range of along-lever offsets) with an unusually open gripper. A cleaner design avoids this: let the shift grow linearly with the hand's approach, zero at the home distance (about 248 mm in front of the lever plane) and the full 45 mm at the handle (11 mm). This needs one extra linear term reading handle_to_eef along the mean door normal; the network then starts exactly in-distribution, the needed inward drift (about 1 mm/step) is absorbed gradually by the policy's own servo, and at the crossing the shift is 94-97% complete, which errs on the safe side for the finger passing the tip. I will build this ramped variant (V7), check that at step 0 its actions equal the original policy's, and measure how large the ramp term is in the turn, pull and hold phases, where it should stay near zero.

```python
lbar = LEV[:, 0, :].mean(0); lbar[2] = 0; lbar /= np.linalg.norm(lbar)
nbar = NRM[:, 0, :].mean(0); nbar[2] = 0; nbar -= (nbar @ lbar) * lbar; nbar /= np.linalg.norm(nbar)
print("mean lever direction lbar", lbar.round(4), "| mean door normal nbar", nbar.round(4), "| ub", ub)
# normal distance of hand in front of lever plane d_n = h2e . n (true normal) and with fixed nbar
dn_true = (obs_trn[:, :, 10:13] * NRM).sum(-1) * 1e3; dn_bar = (obs_trn[:, :, 10:13] @ nbar) * 1e3
print("d_n at t=0: mean %.1f sd %.1f range [%.1f, %.1f] (fixed-normal version mean %.1f sd %.1f range [%.1f, %.1f])" % (dn_true[:, 0].mean(), dn_true[:, 0].std(), dn_true[:, 0].min(), dn_true[:, 0].max(), dn_bar[:, 0].mean(), dn_bar[:, 0].std(), dn_bar[:, 0].min(), dn_bar[:, 0].max()))
D0_MM = 11.0; DSTART = float(dn_bar[:, 0].mean())
D_RAMP = (DSTART - D0_MM) / 1e3
print("ramp: g = 1 - (d_n - %.1f mm)/%.1f mm" % (D0_MM, D_RAMP * 1e3))
pm = phase_masks(O_trn_all, np.tile(np.arange(500), 100))
for k_, mk in pm.items():
    mk2 = mk & np.repeat(suc_tr, 500)
    if mk2.sum() < 5: continue
    v_ = dn_bar.reshape(-1)[mk2]; vt = dn_true.reshape(-1)[mk2]
    print(f"   {k_:46s} d_n(fixed normal) mean {v_.mean():6.1f} sd {v_.std():5.1f} range [{v_.min():6.1f},{v_.max():6.1f}] | true-normal mean {vt.mean():6.1f} | ramp residual 45*(d_n-11)/{D_RAMP*1e3:.0f}: mean {45*(v_.mean()-D0_MM)/(D_RAMP*1e3):+5.1f} mm, range [{45*(v_.min()-D0_MM)/(D_RAMP*1e3):+5.1f},{45*(v_.max()-D0_MM)/(D_RAMP*1e3):+5.1f}]")
# at crossing time
dn_cross = np.array([dn_bar[e_i, t_i] for e_i, t_i in zip(S_.ep.astype(int).values, S_.t.astype(int).values)])
print("d_n at finger-crossing time: mean %.1f sd %.1f range [%.1f, %.1f] -> g mean %.3f range [%.3f, %.3f] -> shift %.1f mm (range %.1f..%.1f)" % (dn_cross.mean(), dn_cross.std(), dn_cross.min(), dn_cross.max(),
      1 - (dn_cross.mean() - D0_MM) / (D_RAMP * 1e3), 1 - (dn_cross.max() - D0_MM) / (D_RAMP * 1e3), 1 - (dn_cross.min() - D0_MM) / (D_RAMP * 1e3), 45 * (1 - (dn_cross.mean() - D0_MM) / (D_RAMP * 1e3)), 45 * (1 - (dn_cross.max() - D0_MM) / (D_RAMP * 1e3)), 45 * (1 - (dn_cross.min() - D0_MM) / (D_RAMP * 1e3))))
```