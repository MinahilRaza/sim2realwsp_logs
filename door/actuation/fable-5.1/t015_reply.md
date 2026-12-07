HYPOTHESIS: The failing target episodes are exactly those whose arm posture drifts far out of the training range during the handle turn (joint z-scores +6 to +7, eef tilt quat ≈ −0.10 vs −0.02), where the posture-reading hidden units switch to the "pulling" pattern and cut joint-1 effort (a[1] ≈ 0.05) before the latch releases; successes keep a near-training posture and a[1] ≈ 0.95.

The per-episode table makes the mechanism bimodal and clean: all 8 new target failures have window posture z ≈ +6.5 (joint 0), −7 (joint 2) and quat_site[2] ≈ −0.1, whereas all 11 successes stay within z ≈ 2.5 and the latch releases at 1.22-1.27 rad just as in training. The remaining question for choosing a cause-level fix is how the drift develops: gradually (compliance/lag during the whole turn) or as a discrete slip event, and whether it starts at the grasp. I will tabulate joint 0 / joint 2 / quat_site[2] at handle angles 0.15, 0.3, 0.45, 0.6, 0.75, 0.9 for each target episode (and training reference means) to see when failing and successful episodes separate.

```python
levels = [0.05, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9]
def at_levels(O, e, col):
    h = O[e, :, 13]; vals = []
    for L in levels:
        idx = np.where(h > L)[0]
        vals.append(O[e, idx[0], col] if len(idx) else np.nan)
    return np.array(vals)
ref_q0 = np.nanmean([at_levels(O_tr, e, 14) for e in range(100)], 0); ref_q0s = np.nanstd([at_levels(O_tr, e, 14) for e in range(100)], 0)
ref_qs = np.nanmean([at_levels(O_tr, e, 58) for e in range(100)], 0); ref_qss = np.nanstd([at_levels(O_tr, e, 58) for e in range(100)], 0)
ref_t = np.nanmean([at_levels(np.arange(500)[None, :, None].repeat(100, 0).astype(float), e, 0) for e in range(100)], 0)
print('handle levels      ', levels)
print('train q0 mean      ', ref_q0.round(3), ' sd', ref_q0s.round(3))
print('train quat_site2   ', ref_qs.round(3), ' sd', ref_qss.round(3))
print('train t at level   ', ref_t.round(0))
print('TARGET: ep succ | q0 at levels | quat_site2 at levels | t at levels')
Tidx = np.arange(500)[None, :, None].repeat(20, 0).astype(float)
for e in range(20):
    print(e, int(tg['success'][e]), at_levels(O_tg, e, 14).round(3), at_levels(O_tg, e, 58).round(3), at_levels(Tidx, e, 0))
```