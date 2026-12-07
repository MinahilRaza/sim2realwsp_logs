HYPOTHESIS: The target pot is ~20% larger and heavier (bar/rim/wall 2.8 cm higher, 1.4 cm further out relative to the robots). During its descend-and-retract approach the policy's inner finger must pass over the pot wall (eef 5-6.5 cm short of the bar) with the fingertip above the rim. In the target the start is ~2.7 cm lower relative to the rim, and the policy's retract:descent ratio (~0.85) is borderline for that, so the fingertip often lands on the rim and wedges; the proprioceptive hold set-point leaves the bottom marginal.

Run 73 refutes coupling the descent to grasp readiness. Readiness only rises once the gripper is low, so the arm hovers forever and the training approach collapses (clean 0.00-0.04). It also reminds me that my free-space "clean" metric is poorly calibrated: the original policy scores 0.40 in training versus 90% real success. A better geometric reading of the data is that the decisive event is the inner finger crossing the wall top. That needs only a modest improvement in the retract:descent ratio, not full alignment before descent, which would explain why the j2 scaling looked weak under the overly strict metric. To rank candidate fixes correctly, I will calibrate a wedge predictor on recorded episodes (training and target, wedge = ≥10-step dwell in the jam region) from simple trajectory features:
- (a) minimum height while the eef is 5-6.5 cm short of the bar (inner finger over the wall),
- (b) height when 3.2 cm short (outer finger over the bar),
- (c) the old crossing-out.

The feature that separates wedges best becomes the surrogate metric.

```python
def traj_features(O, r, T=120):
    R = potframe(O[:, :T], r); f = {}
    wall = (R[:, :, 0] > -0.065) & (R[:, :, 0] < -0.050)
    f['wall_minup'] = np.array([R[e, wall[e], 2].min() if wall[e].any() else np.nan for e in range(len(R))])
    barz = (R[:, :, 0] > -0.04) & (R[:, :, 0] < -0.025)
    f['bar_minup'] = np.array([R[e, barz[e], 2].min() if barz[e].any() else np.nan for e in range(len(R))])
    oc_, _, _ = approach_metrics(O[:, :T], r, thr=0.02); f['cross_out'] = oc_
    return f
rows = []
for name, O in [('TRAIN', Otr), ('TARGET', Otg)]:
    for r in (0,1):
        R = potframe(O, r); jr = jam_region(R[:, :200])
        dw = np.array([np.max(np.convolve(jr[e].astype(float), np.ones(10), 'valid')) >= 10 for e in range(len(O))])
        f = traj_features(O, r)
        for e in range(len(O)): rows.append((name, r, dw[e], f['wall_minup'][e], f['bar_minup'][e], f['cross_out'][e]))
df = pd.DataFrame(rows, columns=['env','robot','wedge','wall_minup','bar_minup','cross_out'])
from sklearn.metrics import roc_auc_score
for feat in ['wall_minup', 'bar_minup', 'cross_out']:
    d = df.dropna(subset=[feat])
    auc = roc_auc_score(d['wedge'], -d[feat])
    print(f"{feat}: AUC (lower -> wedge) {auc:.3f}  n={len(d)} wedges {int(d['wedge'].sum())}; median wedge {np.median(d[d.wedge][feat])*100:.2f} cm vs no-wedge {np.median(d[~d.wedge][feat])*100:.2f} cm")
    for thr in [0.015, 0.02, 0.025, 0.03] if feat != 'cross_out' else [-0.05, -0.04, -0.03, -0.02]:
        m = d[feat] < thr
        print(f"     {feat} < {thr*100:.1f}: wedge rate {d['wedge'][m].mean():.2f} (n{m.sum()}) | >=: {d['wedge'][~m].mean():.2f} (n{(~m).sum()})")
print("missing wall-zone passes:", df['wall_minup'].isna().sum(), " wedge among those", df[df.wall_minup.isna()]['wedge'].mean())
```