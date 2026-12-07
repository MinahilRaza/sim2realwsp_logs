HYPOTHESIS: Robot0's joint damping in the target environment is about half the training value, so robot0 moves too fast and overshoots, disturbing the pot during reach, grasp and hold.

On fast target joint-steps near the handle, A brakes by -0.31 on average along the direction of motion. That is 70% of the unclipped -K|v| = -0.43; the rest is lost to clipping. Slow states change by only about 0.08, so the correction concentrates where intended. In training data the braking is smaller (-0.10) because fast motion there is mostly under saturated commands. A with s=1 brakes less (-0.24), another reason to keep s=0.87.

A new concern is the grippers: their command changes sign on 2-3% of approach and grasp-to-lift steps. If I recall robosuite correctly, the Panda gripper integrates sign(action), so even a small change of sign moves the fingers; I treat that as an assumption and check it in the data. I will:
- check from the recorded finger positions whether finger motion follows the sign or the magnitude of the gripper command;
- look at how large the original command was on steps that flip;
- check whether the flips are biased toward opening during grasp and hold, which could cause drops.

If finger motion follows the sign, the flips sit at |a| ≈ 0 and the bias is near zero, the leak is harmless noise. Otherwise I should choose relay units that leave the gripper rows alone.

```python
# 1) does finger motion follow sign or magnitude of the gripper command? (train data, robot0)
obs = tr['obs']; acts = tr['actions']
gq = obs[..., OBS_FIELDS['robot0_gripper_qpos']]
width = gq[..., 0] - gq[..., 1]
dw = width[:, 1:] - width[:, :-1]
a7 = acts[:, :-1, 7]
for lo, hi in [(-1, -0.5), (-0.5, -0.1), (-0.1, 0), (0, 0.1), (0.1, 0.5), (0.5, 1.01)]:
    mk = (a7 >= lo) & (a7 < hi)
    # restrict to steps where fingers are not at a limit / not blocked: use mid-range widths
    mk2 = mk & (width[:, :-1] > 0.01) & (width[:, :-1] < 0.07)
    print('a7 in [%5.2f,%5.2f): n=%6d  mean dwidth (mid-range) %+.4f  (n mid %d)' % (lo, hi, mk.sum(), dw[mk2].mean() if mk2.any() else np.nan, mk2.sum()))
# 2) flipped steps: original magnitude and direction of change
for D, nm in [(tg, 'target'), (tr, 'train')]:
    o = D['obs']; po = np.clip(pre_out(Wo, o), -1, 1); pa = np.clip(pre_out(A_, o), -1, 1)
    for gi_, lab_ in [(7, 'grip0'), (15, 'grip1')]:
        fl = np.sign(pa[..., gi_]) != np.sign(po[..., gi_])
        mag = np.abs(po[..., gi_])[fl]
        ph = D['phases']; held = ph[..., 2] if gi_ == 7 else ph[..., 3]
        print('%-6s %s flips %d: |orig a| q50 %.3f q90 %.3f max %.3f | mean change (all) %+.4f, while grasped %+.4f, flips to open while grasped %d / to close %d'
              % (nm, lab_, fl.sum(), np.median(mag), np.quantile(mag, 0.9), mag.max(),
                 (pa[..., gi_]-po[..., gi_]).mean(), (pa[..., gi_]-po[..., gi_])[held].mean(),
                 (fl & held & (pa[..., gi_] < 0)).sum(), (fl & held & (pa[..., gi_] > 0)).sum()))
```