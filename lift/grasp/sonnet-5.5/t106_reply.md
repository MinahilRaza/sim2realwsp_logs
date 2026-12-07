HYPOTHESIS: The target's sticky tilted holds (eps 16 and 18) are states where the arm is completely frozen (joint_acc and joint_vel near zero) while the cube lies tilted and unlifted, which does not occur in training; a release gate on exactly that signature could convert them into regrasps without touching normal holds.

Run 104 shows the difference in persistence: tilted unlifted holds last 5-33 steps in training (and 6 of 9 such episodes succeed) but 370 and 257 steps in the target (eps 16 and 18). A release gate on tilt alone would also interrupt the training episodes that resolve themselves, so I need a discriminator for "frozen". Earlier runs showed that in frozen states |joint_acc| has a median of 0.007 and |joint_vel| 0.004, while normal holds chatter at |joint_acc| around 2. I'll test a candidate condition on all recorded data before building anything: cube not lifted (z < 0.835), fingers 30-62 mm, gz > -3 cm, norm(joint_acc) < 0.05 and norm(joint_vel) < 0.02. I'll count the steps per episode, where they occur relative to the grasp, and the outcomes. The condition is acceptable only if it fires in the frozen target episodes and almost nowhere else, especially not in clean lifts (just before lift onset).

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
F = OBS_FIELDS
def frozen_cond(O, ja_thr=0.05, jv_thr=0.02):
    fs = (O[:, :, 56] - O[:, :, 57]) * 1000
    ja = np.linalg.norm(O[:, :, F['joint_acc']], axis=2); jv = np.linalg.norm(O[:, :, F['joint_vel']], axis=2)
    c = (O[:, :, 2] < 0.835) & (fs > 30) & (fs < 62) & (O[:, :, 9]*100 > -3.0) & (ja < ja_thr) & (jv < jv_thr)
    c[:, :60] = False
    return c, ja, jv
for label, O, S in (("TRAIN", TR_O, TR_S), ("TARGET", TG_O, TG_S)):
    c, ja, jv = frozen_cond(O)
    eps = np.where(c.any(1))[0]
    print(f"{label}: episodes with frozen-cond steps: {len(eps)}  total steps {c.sum()}")
    for e in eps:
        idx = np.where(c[e])[0]
        print(f"   ep {e:3d} success={int(S[e])} n={len(idx):3d} first t={idx[0]:3d} last t={idx[-1]:3d}")
# discriminating power: distribution of norm(ja) in clean pre-lift windows (8 steps before lift onset) and hold (20-100 after) vs frozen steps
c_tg, ja_tg, jv_tg = frozen_cond(TG_O)
pre, hold = [], []
for e in range(100):
    j = np.where(TR_O[e, :, 2] > 0.84)[0]
    if len(j) and 20 < j[0] < 300:
        pre.append(np.linalg.norm(TR_O[e, j[0]-8:j[0]+1, F['joint_acc']], axis=1))
        hold.append(np.linalg.norm(TR_O[e, j[0]+20:j[0]+100, F['joint_acc']], axis=1))
pre = np.concatenate(pre); hold = np.concatenate(hold)
print("norm(ja) quantiles pre-lift (1,5,50%):", np.quantile(pre, [.01, .05, .5]), " hold (1,5,50%):", np.quantile(hold, [.01, .05, .5]))
print("min norm(ja) over all pre-lift windows:", pre.min(), " over hold:", hold.min())
fr = ja_tg[16, 120:480]; print("frozen ep16 norm(ja) quantiles:", np.quantile(fr, [.05, .5, .95]))
# single-joint version: which joints have the largest chatter in hold, and their |ja_i| distributions
hj = np.concatenate([TR_O[e, np.where(TR_O[e,:,2]>0.84)[0][0]+20:np.where(TR_O[e,:,2]>0.84)[0][0]+100][:, F['joint_acc']] for e in range(100) if len(np.where(TR_O[e,:,2]>0.84)[0]) and 20 < np.where(TR_O[e,:,2]>0.84)[0][0] < 300])
print("hold |ja_i| median per joint:", np.median(np.abs(hj), axis=0), " 5% quantile:", np.quantile(np.abs(hj), .05, axis=0))
print("frozen ep16 |ja_i| median per joint:", np.median(np.abs(TG_O[16, 120:480][:, F['joint_acc']]), axis=0))
```