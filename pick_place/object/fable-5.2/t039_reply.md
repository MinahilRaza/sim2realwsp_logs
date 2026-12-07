HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower); the policy closes its fingers on a timed schedule with no dependence on hand height relative to the carton, so on the short carton the fingers close above or at its top; in addition, lateral misalignment of the carton between the fingers at contact (about 2 cm in failures versus 0.5 cm in successes, in both environments) may decide whether a late grasp works, and I need to understand how it interacts with the height problem.

Two findings. First, the approach servo is height-aware: at the first close command the carton's vertical axis crosses the pad plane at x_pad ≈ 0.2 cm regardless of arrival height (slope -0.06 to -0.12), while the gripper-frame relative x varies with height exactly as that geometry requires (slope -0.6), so holding the fingers open during a further descent should not push the hand off-centre along x. Second, a new factor: the offset along the finger-closing axis, y_pad, is about 2 cm at contact in failures and 0.5 cm in successes, in both environments. I need the per-episode picture: y_pad at the first close and at contact for the target episodes and their matched training episodes, to see whether the lateral offset is the same in both environments at the first close (same trajectory) and whether it is corrected during the descent.

```python
print('seed | TARGET: succ h_close y_pad@close x_pad@close | h_contact y_pad@contact x_pad@contact | min q0 before contact || TRAIN: succ h_close y_pad@close | h_contact y_pad@contact')
for i, s in enumerate(seeds):
    a = df[(df.env == 'target') & (df.ep == i)].iloc[0]; b = df[(df.env == 'train') & (df.ep == s)].iloc[0]
    r = contact_stats(obs_tg, act_tg, i); tc = int(r[0]); qmin = obs_tg[i, fc_tg[i]:tc, 60].min() if tc > fc_tg[i] else np.nan
    print(f' {s:2d} | {int(a.succ)} {a.h_close:.3f} {a.ypad_close * 100:+5.1f} {a.xpad_close * 100:+5.1f} | {a.h_contact:.3f} {a.ypad_contact * 100:+5.1f} {a.xpad_contact * 100:+5.1f} | {qmin:.3f} || {int(b.succ)} {b.h_close:.3f} {b.ypad_close * 100:+5.1f} | {b.h_contact:.3f} {b.ypad_contact * 100:+5.1f}')
# time course of y_pad for a few target episodes from first close to contact
for i in [1, 4, 6, 11, 13, 16]:
    r = contact_stats(obs_tg, act_tg, i); tc = int(r[0]); ts = list(range(fc_tg[i] - 6, tc + 1, 3))
    xp, yp, _ = pad_offset(obs_tg[i, ts])
    print(f'target seed {seeds[i]} succ {int(tg["success"][i])}: t {ts}')
    print('    y_pad cm', (yp * 100).round(1), ' x_pad cm', (xp * 100).round(1), ' h cm', ((obs_tg[i, ts, 51] - obs_tg[i, ts, 9]) * 100).round(1), ' q0 mm', (obs_tg[i, ts, 60] * 1000).round(0))
# relation of y_pad at contact to carton position (far corner?) in training
d = df[df.env == 'train']; my_ = obs_tr[:, 5, 8]; mx_ = obs_tr[:, 5, 7]
print('train corr(y_pad@contact, carton y) %.2f, corr(|y_pad|@contact, carton y) %.2f, corr(y_pad@close, carton y) %.2f, corr with carton x %.2f' % (np.corrcoef(d.ypad_contact, my_)[0, 1], np.corrcoef(d.ypad_contact.abs(), my_)[0, 1], np.corrcoef(d.ypad_close, my_)[0, 1], np.corrcoef(d.ypad_close, mx_)[0, 1]))
for lo, hi in [(0, 0.005), (0.005, 0.01), (0.01, 0.015), (0.015, 0.02), (0.02, 0.1)]:
    m = (d.ypad_contact.abs() >= lo) & (d.ypad_contact.abs() < hi); print(f'   train |y_pad|@contact in [{lo},{hi}): n {m.sum():2d} success {d.succ[m].mean() if m.sum() else float("nan"):.2f}')
```