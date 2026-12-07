HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy starts a saturated, feed-forward shoulder descent at step 0 and relies on it taking about 25 steps to reach the handle bars, the time the feedback-steered joints need to align the gripper; in the target the bars are reached after about 12-15 steps with the gripper still about 5 cm inside the handle bar, so the fingers land on the rim or a bar and stay pressed there; and because grasp and hold heights are regulated from the robot's own joint angles, the pot ends about 2.8 cm lower relative to the success line.

The affine version of component B passes the checks that matter most: together with the shoulder delay it gives 85% and 79% clean touchdowns on the 100 target starts (the exact shift gave 81-85% and 75-77%), it leaves the predicted training approach identical to the delay alone, and on recorded target hold states it raises the intended upward command (robot0 from 24.0 to 30.6 mm, robot1 from 10.6 to 20.5 mm). Two things need a closer look. The size signal is not exactly zero in training once the pot tilts (median -0.03, and very negative when the pot has toppled), so training actions change slightly (rms 0.08); I want to know in which phases and how large the implied height offset is. And the affine approximation differs from the exact shift by 0.31 rms in action units on recorded target states, which I need to calibrate against the effect of a few millimetres of perceived height. I will also test how the delay strength affects the predicted approach (a few multiples of the early drive), including the 2% of cases that had not come down within 90 steps, to see whether the chosen strength sits on a plateau or near a cliff.

```python
# (a) size signal and action change in training by phase
s_tr = s_of(obs_tr); tilt_tr = np.degrees(np.arccos(np.clip(quat_to_mat(obs_tr[..., 3:7])[..., 2, 2], -1, 1)))
aB = aB_tr.reshape(100, 500, 16)
for name, sl, sel in (('approach t<30', slice(0, 30), np.arange(100)), ('grasp/lift t30-100', slice(30, 100), tr_s), ('hold t>=150 (successes)', slice(150, 500), tr_s), ('t>=150 (failed episodes)', slice(150, 500), np.where(tr['success'] == 0)[0])):
    d = aB[sel][:, sl] - act_tr[sel][:, sl]
    print(f'TRAIN {name:26s}: tilt deg pct 50/95/99 {np.percentile(tilt_tr[sel][:, sl], [50, 95, 99]).round(1)}; s pct 1/50 {np.percentile(s_tr[sel][:, sl], [1, 50]).round(3)}; implied height offset mm (median) {np.median(s_tr[sel][:, sl]) * 28:.1f}; rms action change {np.sqrt((d**2).mean()):.3f}; arm joints only {np.sqrt((np.delete(d, [7, 15], axis=-1)**2).mean()):.3f}; gripper sign flips {(np.sign(aB[sel][:, sl][..., [7, 15]]) != np.sign(act_tr[sel][:, sl][..., [7, 15]])).mean():.4f}')
# (b) calibration: action difference caused by 5 mm of perceived height (exact shifts 2.8 vs 2.3 cm) on the same target states
a_23 = policy_act(W_orig, virt_zonly(sub, db=0.0115).reshape(-1, 119))
print('calibration on TARGET states: rms |exact 2.8cm - exact 2.3cm| =', np.sqrt(((a_exact - a_23)**2).mean()).round(3), ' (affine-vs-exact was 0.313)')
tilt_tg = np.degrees(np.arccos(np.clip(quat_to_mat(obs_tg[..., 3:7])[..., 2, 2], -1, 1)))
print('target tilt deg pct 50/95/99 in successes t>=150:', np.percentile(tilt_tg[succ_i][:, 150:], [50, 95, 99]).round(1), ' s pct 1/50:', np.percentile(s_of(obs_tg[succ_i][:, 150:]), [1, 50]).round(3))

# (c) delay strength: multiples of the early feed-forward drive, with B; target starts (b=0.084) and train starts (b=0.07), 150 steps
for mult in (0.7, 0.85, 1.0, 1.15):
    gm = {r: mult * med_early[r] for r in (0, 1)}
    Wm = edit_shoulder_dir(W_B, d_c2, mref_c2, gm)
    Pm, Am = free_rollout(lambda o, Wm=Wm: policy_act(Wm, o), init_T, 150); rm = {r: touchdown(Pm, r, 0.084) for r in (0, 1)}
    Pt, At = free_rollout(lambda o, Wm=Wm: policy_act(Wm, o), obs_tr[:, 0], 150); rt = {r: touchdown(Pt, r, 0.07) for r in (0, 1)}
    line = f'delay x{mult}: TARGET clean r0 {np.nanmean(rm[0]["sd"] > 0.004):.2f} r1 {np.nanmean(rm[1]["sd"] > 0.004):.2f}, both {np.mean((rm[0]["sd"] > 0.004) & (rm[1]["sd"] > 0.004)):.2f}; t_touch med {np.median(rm[0]["t"][rm[0]["t"]>=0]):.0f}/{np.median(rm[1]["t"][rm[1]["t"]>=0]):.0f}; not down in 150: {(rm[0]["t"] < 0).mean():.2f}/{(rm[1]["t"] < 0).mean():.2f}'
    line += f' | TRAIN clean r0 {np.nanmean(rt[0]["sd"] > 0.004):.2f} r1 {np.nanmean(rt[1]["sd"] > 0.004):.2f}, both {np.mean((rt[0]["sd"] > 0.004) & (rt[1]["sd"] > 0.004)):.2f}; t_touch med {np.median(rt[0]["t"][rt[0]["t"]>=0]):.0f}/{np.median(rt[1]["t"][rt[1]["t"]>=0]):.0f}; not down in 150: {(rt[0]["t"] < 0).mean():.2f}/{(rt[1]["t"] < 0).mean():.2f}'
    print(line)
print('reference: original policy TARGET both clean', np.mean((res_b[0]['sd'] > 0.004) & (res_b[1]['sd'] > 0.004)).round(2), ' TRAIN both clean (pred)', np.mean((res_a[0]['sd'] > 0.004) & (res_a[1]['sd'] > 0.004)).round(2), ' (recorded)', np.mean((rec_a[0]['sd'] > 0.004) & (rec_a[1]['sd'] > 0.004)).round(2))
```