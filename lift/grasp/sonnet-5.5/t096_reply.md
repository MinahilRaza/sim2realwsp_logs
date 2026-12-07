HYPOTHESIS: The absorbing "closed on nothing" state (fingers fully closed, cube 3-6 cm below the eef, arm frozen, a7 stuck positive) accounts for 6 of the 12 failures across train and target, and the policy itself leaves it if the fingers are opened.

Run 94 gives the gate's footprint. In the 6 absorbing failures (train eps 22, 57, 65, 89 and 37/8, target ep 15), the condition "gz < -3 cm and fs < 62 mm" holds for 140-395 steps while the arm is frozen at |a| of 0.005-0.025. In the successful episodes it holds only (a) in the first 5 steps of every episode, an initial transient where the cube is far below the eef, and (b) in 6 late recoveries in training (eps 15, 16, 18, 23, 54, 67), which the policy escaped on its own. Target ep 6 and 16 (high grasp that slips, open and idle) are not covered, so the gate is only part of the answer. Before building anything, I'll check causally that the policy wakes up when the fingers are open: in the frozen steps (target ep 15, train 22, 57, 65, 89, from step 150 on), I'll set the finger positions to a range of opening widths with zero finger velocity and look at the arm action size, its vertical direction, and a7.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
F = OBS_FIELDS
gq, gv = F['gripper_qpos'], F['gripper_qvel']
W = current_weights()
fs_of1 = lambda o: (o[..., gq][..., 0] - o[..., gq][..., 1]) * 1000
frozen = []
for name, O, e in (("TG", TG_O, 15), ("TR", TR_O, 22), ("TR", TR_O, 57), ("TR", TR_O, 65), ("TR", TR_O, 89)):
    for t in range(150, 500, 5):
        o = O[e, t]
        if o[9]*100 < -3 and fs_of1(o) < 30:
            frozen.append(o)
frozen = np.array(frozen); print("frozen samples", len(frozen), " mean gz", frozen[:, 9].mean()*100, " mean fs", fs_of1(frozen).mean())
# eef-motion direction toward cube: the arm action's effect on eef z unknown w/o Jacobian; use a proxy: the mean arm action in the approach phase (train, 20 steps before close onset)
appr = []
for e in range(100):
    i = np.where(TR_A[e, 50:, 7] > 0.3)[0]
    if len(i):
        t = i[0] + 50; appr.append(TR_A[e, max(t-15, 0):t, :7].mean(0))
appr = np.array(appr).mean(0); print("mean approach-phase arm action", appr, "norm", np.linalg.norm(appr))
a0 = policy_act(W, frozen)
print("original: |a_arm| %.3f  a7 %+.2f  proj on approach dir %.3f" % (np.abs(a0[:, :7]).mean(), a0[:, 7].mean(), a0[:, :7].mean(0) @ appr / np.linalg.norm(appr)))
q0 = np.mean(frozen[:, gq], axis=0); print("closed qpos", q0)
for fs_target in (1, 20, 40, 55, 62, 70, 80):
    O2 = frozen.copy()
    # symmetric fingers: qpos0 = +fs/2, qpos1 = -fs/2 (mm -> m)
    O2[:, gq[0] if isinstance(gq, slice) else 56] = fs_target / 2000.0
    O2[:, 57] = -fs_target / 2000.0
    O2[:, gv] = 0.0
    a = policy_act(W, O2)
    print(f"fs={fs_target:3d} mm: |a_arm| {np.abs(a[:, :7]).mean():.3f}  a7 {a[:, 7].mean():+.2f}  frac a7>0 {np.mean(a[:,7]>0):.2f}  proj on approach dir {a[:, :7].mean(0) @ appr / np.linalg.norm(appr):+.3f}")
```