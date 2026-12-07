HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The mapping does not push any episode toward the low-approach jam: the minimum approach height rises by 2.9 mm on average (never falls), all successful episodes stay above -11.6 mm, and with the target lever top about 6 mm lower the palm clears the lever top by 6-14 mm at crossing against -4 to +2.5 mm in training. In the crossing window the true hand is 44.2 ± 0.8 mm inward of the habitual position, 4.7 mm closer to the door and 5.0 mm higher, all in harmless directions. One side effect I have not examined is the gripper: when the original policy finds its hand further out along the lever than usual it commands the gripper more open (by 0.4 to 0.9 at 45 mm), and at the first steps the edited policy commands -0.36 where the original commands +0.33. So under the edit the fingers may open earlier in the reach than in training, and the finger crossing normally happens partly through the fingers opening. I will check in the training data whether episodes that start further out along the lever open the gripper earlier and still succeed, and where the door-side finger would be relative to the tip if the fingers were already fully open when the hand reaches the lever plane.

```python
gap_tr = (obs_trn[:, :, 60] - obs_trn[:, :, 61]) * 1e3
grip_tr = act_trn[:, :, 7]
print("TRAIN (successes): finger gap (mm) and gripper command vs time, split by initial along-lever offset x0 tercile")
x0s = x0_tr[:, 0]; qx3 = np.quantile(x0s[suc_tr], [0, 1/3, 2/3, 1])
for t_ in [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]:
    line = f"  t={t_:2d}:"
    for k_ in range(3):
        mk = suc_tr & (x0s >= qx3[k_]) & (x0s <= qx3[k_ + 1])
        line += f" x0[{qx3[k_]:+5.0f},{qx3[k_+1]:+5.0f}]: gap {gap_tr[mk, t_].mean():5.1f} (max {gap_tr[mk, t_].max():5.1f}) cmd {grip_tr[mk, max(0,t_-2):t_+3].mean():+.2f} |"
    print(line)
# time at which gap first exceeds 20 mm vs x0, and vs crossing time
t_open = np.array([first_idx(gap_tr[i] > 20) for i in range(100)]).astype(float)
sl, ic, rr, pp, se = stats.linregress(x0s[suc_tr], t_open[suc_tr]); print("gap>20mm time vs x0: slope %.3f steps/mm (r=%.2f, p=%.2g); mean %.1f sd %.1f range %d..%d" % (sl, rr, pp, t_open[suc_tr].mean(), t_open[suc_tr].std(), t_open[suc_tr].min(), t_open[suc_tr].max()))
# edited vs original gripper command on the recorded early states (valid as states for both envs before contact)
Oe = obs_trn[:, :36].reshape(-1, 64).astype(np.float64)
ge = policy_act(Wcur, Oe)[:, 7].reshape(100, 36); go = policy_act(Worig, Oe)[:, 7].reshape(100, 36)
print("gripper command on recorded early states (orig trajectory): t | orig mean | edited mean | edited by x0 tercile")
for t_ in [0, 2, 5, 10, 15, 20, 25, 30, 35]:
    print(f"   t={t_:2d} | {go[:, t_].mean():+.2f} | {ge[:, t_].mean():+.2f} | " + " ".join(f"{ge[(x0s >= qx3[k_]) & (x0s <= qx3[k_+1]), t_].mean():+.2f}" for k_ in range(3)))
# hand yaw relative to door normal: offset of the door-side finger from hand centre when open (x and y components per mm of half-gap)
ff = []
for i in np.where(suc_tr)[0][:40]:
    f1, f2, xdir, A_ = finger_tracks(TR, i); t_ = int(S_.set_index('ep').t.get(i, 45)); half = obs_trn[i, t_, 60]
    ff.append(((f1[t_, 0] - loc_tr[i, t_, 0]) / max(half, 1e-4), (f1[t_, 1] - loc_tr[i, t_, 1]) / max(half, 1e-4)))
ff = np.array(ff); print("door-side finger offset from hand centre per unit half-gap at crossing: along lever %.2f±%.2f, toward door %.2f±%.2f" % (ff[:, 0].mean(), ff[:, 0].std(), ff[:, 1].mean(), ff[:, 1].std()))
```