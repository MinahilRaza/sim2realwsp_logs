HYPOTHESIS: The frozen "closed on nothing" state is left by the policy's own computation once the fingers read as open, so opening them with a narrow gate is a valid way to unfreeze it.

Run 95 crashed because the gripper field is a slice rather than a list, but it already showed the setup: 260 frozen samples with the cube on average 4.7 cm below the eef and fingers at 1.1 mm, original arm action 0.03, a7 +0.80, and an average approach-phase arm action of norm 1.37 to compare against. I'll rerun the counterfactual using the explicit indices 56 and 57 for the finger positions, setting them symmetrically to a range of openings with zero finger velocity. If the arm action grows and aligns with the approach direction at larger openings, the policy's own computation brings the arm back into motion once the fingers are open.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
F = OBS_FIELDS
gv = F['gripper_qvel']
W = current_weights()
for fs_target in (1, 20, 40, 55, 62, 70, 80):
    O2 = frozen.copy()
    O2[:, 56] = fs_target / 2000.0
    O2[:, 57] = -fs_target / 2000.0
    O2[:, gv] = 0.0
    a = policy_act(W, O2)
    print(f"fs={fs_target:3d} mm: |a_arm| {np.abs(a[:, :7]).mean():.3f}  a7 {a[:, 7].mean():+.2f}  frac a7>0 {np.mean(a[:,7]>0):.2f}  proj on approach dir {a[:, :7].mean(0) @ appr / np.linalg.norm(appr):+.3f}")
# also: what is the mean approach-phase |a_arm| and a7 in training for reference (20 steps before close onset)
ref_abs = []
for e in range(100):
    i = np.where(TR_A[e, 50:, 7] > 0.3)[0]
    if len(i):
        t = i[0] + 50; ref_abs.append(np.abs(TR_A[e, max(t-15, 0):t, :7]).mean())
print("reference approach-phase mean |a_arm|", np.mean(ref_abs))
# eef-to-cube geometry of frozen samples for the record
print("frozen gx,gy,gz (cm) mean:", frozen[:, 7:10].mean(0) * 100, " sd:", frozen[:, 7:10].std(0) * 100)
```