HYPOTHESIS: unknown. The target differs from training by a very small physical change. The first differences are about 1e-5, in joint_acc and gripper_qvel at steps 2–5, so it is not an observation or action change. Most episodes still end with the same return, so the change has to matter only in some situations.

Now I'll quantify how the difference grows. I'll look at when each pair diverges by more than 2 mm in eef position or cube position, and compare the cube z, finger opening, gripper-to-cube vector and a7 for the failing episodes against their training twins.

```python
import numpy as np
np.set_printoptions(linewidth=200, suppress=True)
def first_big(e, sl, thr):
    d = np.abs(O_tr[e][:,sl]-O_tg[e][:,sl]).max(1)
    idx = np.where(d>thr)[0]
    return int(idx[0]) if len(idx) else -1
rows=[]
for e in range(20):
    rows.append((e, int(tr['success'][e]), int(tg['success'][e]),
                 first_big(e, OBS_FIELDS['eef_pos'], 2e-3), first_big(e, OBS_FIELDS['cube_pos'], 2e-3),
                 first_big(e, OBS_FIELDS['gripper_qpos'], 1e-3), first_big(e, OBS_FIELDS['joint_vel'], 0.05)))
print(pd.DataFrame(rows, columns=['ep','tr_s','tg_s','eef2mm','cube2mm','grip1mm','jvel.05']))
# time of first lift in train (cube z>0.84) and in target
lift_tr = [int(np.argmax(tr['is_success'][e])) if tr['is_success'][e].any() else -1 for e in range(20)]
lift_tg = [int(np.argmax(tg['is_success'][e])) if tg['is_success'][e].any() else -1 for e in range(20)]
print('first lift tr', lift_tr); print('first lift tg', lift_tg)
# cube z trace for failing eps
for e in [6,15,16,18,0,8]:
    print('ep',e)
    for nm,O in (('tr',O_tr),('tg',O_tg)):
        print(nm,'cz  ', O[e,::20,2].round(3)[:25])
        print(nm,'fing', O[e,::20,56].round(3)[:25])
        print(nm,'a7  ', (A_tr if nm=='tr' else A_tg)[e,::20,7].round(1)[:25])
```