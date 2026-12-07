HYPOTHESIS: The target has lower friction between the pads and the cube, so grasps that rely on corner contact (cubes yawed far from the gripper axes) and pinches at the edge of the pads slip or get squeezed out, which the original policy only barely avoids in training.

Run 92 rules out a simple "close later" gate. The policy starts closing 1-3 cm above the final grasp height and keeps descending about 1 cm while the fingers close, and the success rate does not rise steadily with the onset gz (100% for -2 to -1.5 cm, 81% for -1.5 to -1 cm in training). The target failures that look like squeezed-out or slipping cubes (ep 15 where the fingers end at 1 mm, ep 0 and 8 which slide 3-5 cm down, ep 6 which partially lifts and slips back) are what low friction would produce. Cube yaw relative to the gripper decides whether the pads touch a flat face or a corner, and in run 85 the failing episodes had large yaw (0, 8 at -45 degrees; 16, 18 at -40 degrees). I will now test that: success versus absolute relative yaw, in the 100 training and the 20 target episodes, using the yaw at the step of the first strong close command. If the failures in the target concentrate at large yaw and training is flat, that supports friction and points to the cube-orientation handling as what the policy lacks.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
F = OBS_FIELDS
cq, eq = F['cube_quat'], F['eef_quat']
def yaw_q(q): 
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.degrees(np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)))
wrap90 = lambda a: (a + 45.0) % 90.0 - 45.0
def yaw_table(O, A, S, label):
    rows = []
    for e in range(O.shape[0]):
        idx = np.where(A[e, 50:, 7] > 0.3)[0]
        if len(idx) == 0: continue
        t = idx[0] + 50
        yr = wrap90(yaw_q(O[e, t, cq]) - yaw_q(O[e, t, eq]))
        rows.append((e, t, yr, S[e]))
    R = np.array(rows, dtype=float)
    print(label, "n", len(R))
    for lo, hi in ((0, 15), (15, 30), (30, 38), (38, 46)):
        m = (np.abs(R[:, 2]) >= lo) & (np.abs(R[:, 2]) < hi)
        if m.sum(): print(f"  |yawrel| in [{lo},{hi}) n={m.sum():3d} success={R[m,3].mean():.2f}")
    return R
Ytr = yaw_table(TR_O, TR_A, TR_S, "TRAIN")
Ytg = yaw_table(TG_O, TG_A, TG_S, "TARGET")
print("target failures (e, t, yawrel):", [(int(r[0]), int(r[1]), round(r[2], 1)) for r in Ytg if r[3] == 0])
print("train failures (e, t, yawrel):", [(int(r[0]), int(r[1]), round(r[2], 1)) for r in Ytr if r[3] == 0])
# does the policy rotate the wrist (joint 7 = a[6]) in response to yaw? correlation of mean a6 during descent with yawrel (train)
a6 = []; yy = []
for r in Ytr:
    e, t = int(r[0]), int(r[1])
    a6.append(TR_A[e, max(t-20, 0):t, 6].mean()); yy.append(r[2])
print("corr(mean a6 in 20 steps before close, yawrel) train:", np.corrcoef(a6, yy)[0, 1], " slope a6 per deg:", np.polyfit(yy, a6, 1)[0])
print("joint7 total rotation during descent vs yawrel: corr", np.corrcoef([TR_O[int(r[0]), int(r[1]), F['joint_pos']][6] - TR_O[int(r[0]), 0, F['joint_pos']][6] for r in Ytr], [r[2] for r in Ytr])[0, 1])
```