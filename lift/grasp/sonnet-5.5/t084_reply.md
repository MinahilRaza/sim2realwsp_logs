HYPOTHESIS: Target contact physics differs slightly from training (less forgiving of marginal grasps), and the policy reads the changed contact response through joint_vel/joint_acc and finger signals, so I need to find which signal diverges first at close onset.

Run 82 only confirmed the normalisation constants are available, so I can now compare in normalised units. I will align all 20 matched episodes at the first step where the gripper command is positive, and for each observation group I will compute the mean absolute normalised difference between target and train at several offsets from -3 to +40 steps. I will also compute the mean absolute action difference per action dimension. If the finger signals (qpos, qvel) diverge first, the change is in the finger/cube contact. If joint_acc diverges first, it is on the arm side. A divergence that appears only after 10 or more steps would indicate that the early closing is identical and only outcomes differ.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
F = OBS_FIELDS
SD = np.sqrt(NORM['obs_var'] + NORM['epsilon'])
groups = ['cube_pos','cube_quat','gripper_to_cube_pos','joint_pos','joint_vel','joint_acc','eef_pos','gripper_qpos','gripper_qvel']
# close onset: first step with a7>0 in train episode
onset = []
for e in range(20):
    i = np.where(TR_A[e,:,7] > 0)[0]
    onset.append(i[0] if len(i) else -1)
onset = np.array(onset)
print("onset", onset)
# first step of any normalised divergence > 0.02 sigma (any field)
d = np.abs(TG_O - TR_O[:20]) / SD
first_div = []
for e in range(20):
    idx = np.where((d[e] > 0.02).any(1))[0]
    first_div.append(idx[0] if len(idx) else -1)
first_div = np.array(first_div)
print("first div", first_div)
print("div - onset", first_div - onset)
offs = [-3, 0, 2, 4, 6, 8, 10, 15, 20, 30, 40]
print("mean |dObs|/sd by group at offsets", offs)
for g in groups:
    sl = F[g]
    row = []
    for o in offs:
        v = []
        for e in range(20):
            t = onset[e] + o
            if 0 <= t < 500:
                v.append(d[e, t, sl].mean())
        row.append(np.mean(v))
    print(f"{g:22s}", np.array(row))
print("mean |dAction| by dim at offsets")
dA = np.abs(TG_A - TR_A[:20])
for k in range(8):
    row = []
    for o in offs:
        v = [dA[e, onset[e]+o, k] for e in range(20) if 0 <= onset[e]+o < 500]
        row.append(np.mean(v))
    print(f"a{k}", np.array(row))
```