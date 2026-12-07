HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 87 located the turn-phase shortfall. The shift estimate itself is accurate (along-lever error at most 1.7 mm, normal error at most 3.3 mm), so the read-out side of the edit is fine. The error comes from applying one constant joint matrix to a shift direction that rotates with the lever: the exact shift pushed through `A_v4` realises only -37.6 mm at mid-turn, while it is right at both ends (-44 mm in approach, -45 mm in hold).

An error that vanishes at both ends and peaks mid-turn can be captured without raising the rank of the edit. The quantity sin(q) + cos(q) - 1 is such a bump, and it is an affine function of the shift vector the edit already computes (the vertical component is proportional to sin q, the horizontal component along the door to cos q). So the refinement would be "joint shift = A'·shift + a0" instead of "A·shift": a first-order expansion about mid-turn instead of through the origin.

Before building it I need to know what it would do in the pull and hold phases, where the handle angle is also large and V4 already overshoots slightly (-47.4 mm in pull). This run measures the handle-angle distribution by phase, the bump value by phase, and the along-lever error per unit bump, to see whether one joint vector scaled by the bump would help the turn without pushing the pull phase further inward. If the pull phase would get worse by more than the turn gains, I will not adopt it.

```python
# 1. handle angle and bump by phase (successful training episodes)
ex_h = lh                                             # horizontal lever direction (unit), per state
bump_true = np.sin(qB) + np.cos(qB) - 1.0
# bump as an affine function of the estimated shift: sin q = dlt_z/0.045 ; cos q = -(dlt . e_door)/0.045, e_door = mean horizontal lever direction
e_bar = lh[(dB < 0.1)].mean(0); e_bar /= np.linalg.norm(e_bar)
w_b = np.array([-e_bar[0], -e_bar[1], 1.0]) / 0.045   # bump_est = w_b . dlt - 1
bump_est = dlt @ w_b - 1.0
al_err = ((dp_c - dl_exact) * lB).sum(1) * 1e3        # along-lever error of constant-A mapping (exact shift), mm; + = too little inward
al_err_d = ((dp_d - dl_exact) * lB).sum(1) * 1e3
rows = []
for pn, mk in phases.items():
    rows.append(dict(phase=pn, n=int(mk.sum()), q_med=np.median(qB[mk]), q_p10=np.quantile(qB[mk], 0.1), q_p90=np.quantile(qB[mk], 0.9), h_med=np.median(hB[mk]),
                     bump_true=bump_true[mk].mean(), bump_est=bump_est[mk].mean(), bump_est_sd=bump_est[mk].std(), err_al_c=al_err[mk].mean(), err_al_d=al_err_d[mk].mean(),
                     err_per_bump=al_err[mk].mean() / max(bump_est[mk].mean(), 1e-9)))
print(pd.DataFrame(rows).round(2).to_string())
print('mean horizontal lever direction e_bar', np.round(e_bar, 3), '| spread of lever yaw (deg):', np.degrees(np.arctan2(lh[:, 1], lh[:, 0])[dB < 0.1]).std().round(1))

# 2. what does the handle do after the door is open? (time course in hold)
hold = hB >= 0.3
print('hold: fraction with q>1.0: %.2f | q<0.2: %.2f | between: %.2f' % ((qB[hold] > 1.0).mean(), (qB[hold] < 0.2).mean(), ((qB[hold] >= 0.2) & (qB[hold] <= 1.0)).mean()))
pull = (hB >= 0.05) & (hB < 0.3)
print('pull: q quantiles 5/50/95:', np.round(np.quantile(qB[pull], [0.05, 0.5, 0.95]), 2))
```