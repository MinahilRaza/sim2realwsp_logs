HYPOTHESIS: Target failures come from "stuck" contact states (tilted or high grasps) that the policy escapes in training only after a delay, because the target's contact is stickier (less cube rotation, less dragging); the policy has no way to break out of them.

Run 89 showed that the frozen tilted states are not a single-input effect: the cube y position (+2.0 sigma), the cube tilt (+2.1 sigma) and the gripper-to-cube y (+1.2 sigma) each restore part of the lift when swapped, and together they restore it fully (projection 1.16). Also, from run 81, train ep 16 and 18 lifted only at steps 195 and 197, so the same states exist in training and are escaped late there, while in the target ep 16 never escapes and ep 18 escapes at 422. This points to stickier contact in the target rather than a different policy input. Ep 6 and 15 behave differently, so I will look at them directly: time series of the cube height, the eef-to-cube z offset, the finger opening, the gripper command and the arm action size, every 6 steps from step 80 to 200, for matched train and target episodes 6, 15 and 16. This will show where each pair diverges and what the policy does while stuck.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
F = OBS_FIELDS
gq = F['gripper_qpos']
def series(O, A, e, ts):
    rows = []
    for t in ts:
        o = O[e, t]
        fs = (o[gq][0] - o[gq][1]) * 1000
        rows.append((t, o[2]*100-80, o[9]*100, o[7]*100, o[8]*100, fs, np.abs(A[e, t, :7]).mean(), A[e, t, 7], np.linalg.norm(o[F['joint_vel']])))
    return np.array(rows)
ts = list(range(78, 200, 6))
hdr = "   t  cz-80  gz(cm)  gx    gy    fs(mm)  |a_arm|  a7   |jv|"
for e in (6, 15):
    print(f"=== episode {e}: TRAIN"); print(hdr)
    for r in series(TR_O, TR_A, e, ts): print(np.round(r, 2))
    print(f"=== episode {e}: TARGET")
    for r in series(TG_O, TG_A, e, ts): print(np.round(r, 2))
```