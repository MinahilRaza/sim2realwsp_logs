HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy's approach is a saturated joint motion toward a grasp posture referenced to the training handle height: the shoulder needs only about 59% of its usual travel in the target (0.157 instead of 0.265 rad) but still runs at full speed, so the fingers reach bar-top height about 10 steps early with the gripper still about 5 cm inside the handle bar, land on the rim or a bar and stay pressed there; the absolute hold height additionally leaves little lift clearance.

The joint-space numbers make the timing problem concrete: home-to-grasp shoulder travel is 0.265 rad (robot0) and 0.253 rad (robot1) in training, and the target grasp posture needs about 0.108 rad less, while the lateral alignment joint (base rotation, travel spread 0.19 rad) is limited by the same speed cap. No single input controls the approach shoulder drive (largest sensitivity about 0.1 per standard deviation against a pre-clip value of 3.4), so it cannot be slowed by re-reading inputs; it has to be reduced where it is produced, and only before the grasp, because the same output lifts the pot afterwards. A linear change of the shoulder output in terms of height or of a slowly decaying phase projection either reverses the shoulder near the grasp or is unbounded, so I am looking for existing second-layer units that are saturated during the open-gripper descent, switch off around touchdown and then stay flat through closing, lift and hold. If such units exist, re-weighting their connection to the shoulder is a bounded, phase-specific change of an identified pathway. I will tabulate per-unit activation statistics by phase and rank candidates.

```python
# per-unit phase statistics of h1 (train), to find units that are saturated in the open-gripper descent and flat afterwards
phases_sl = {'early': (slice(3, 13), np.arange(100)), 'mid': (slice(14, 22), np.arange(100)), 'td': (slice(24, 30), np.arange(100)), 'close': (slice(33, 41), np.arange(100)),
             'lift': (slice(50, 91), tr_s), 'hold': (slice(150, 500), tr_s)}
M = {k: H1_tr[sel][:, sl].reshape(-1, 256).mean(0) for k, (sl, sel) in phases_sl.items()}
S = {k: H1_tr[sel][:, sl].reshape(-1, 256).std(0) for k, (sl, sel) in phases_sl.items()}
# also failed-train episodes and all-late states, to check flatness in less typical situations
late_all = H1_tr[:, 60:].reshape(-1, 256); M['late_all'] = late_all.mean(0); S['late_all'] = late_all.std(0)
post_mean = (M['close'] + M['lift'] + M['hold']) / 3
post_spread = np.max(np.abs(np.stack([M['close'], M['lift'], M['hold']]) - post_mean), 0)
contrast = M['early'] - post_mean
score = np.abs(contrast) - 2 * post_spread - S['late_all']
order = np.argsort(-score)[:25]
print('candidate units (idx): mean early / mid / td / close / lift / hold | std early, td, late_all | W2 shoulder0, shoulder1 | score')
for k in order:
    print(f' {k:3d}: {M["early"][k]:+.2f} {M["mid"][k]:+.2f} {M["td"][k]:+.2f} {M["close"][k]:+.2f} {M["lift"][k]:+.2f} {M["hold"][k]:+.2f} | {S["early"][k]:.2f} {S["td"][k]:.2f} {S["late_all"][k]:.2f} | {W2o[1, k]:+.3f} {W2o[9, k]:+.3f} | {score[k]:.2f}')
# what do the best candidates respond to? correlation with g2h_z of each robot and finger opening over t=0..60
feats = {'g2h0_z': obs_tr[:, :60, 15], 'g2h1_z': obs_tr[:, :60, 18], 'finger0': obs_tr[:, :60, 65], 'finger1': obs_tr[:, :60, 115], 'eef0_z': obs_tr[:, :60, 56], 'eef1_z': obs_tr[:, :60, 106]}
print('\ncorrelations over t=0..59 (train) of top candidates with simple features:')
for k in order[:12]:
    print(f' unit {k:3d}: ' + ', '.join(f'{n} {np.corrcoef(H1_tr[:, :60, k].ravel(), v.ravel())[0, 1]:+.2f}' for n, v in feats.items()))
```