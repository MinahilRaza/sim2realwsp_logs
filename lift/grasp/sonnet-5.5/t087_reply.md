HYPOTHESIS: The target cube is heavier (or its table friction is higher): yawed cubes are rotated less by the closing pads, the cube is dragged less, and the extra load makes marginal grasps slip during the lift.

Run 85 showed that the cube yaw relative to the gripper hardly changes between environments (mean absolute 21.0 vs 21.0 degrees). However, the finger opening 25 steps after onset is larger in the target by about 1 mm on average and by 2-4 mm for strongly yawed cubes (ep 0: 52.1 vs 55.3, ep 8: 45.1 vs 49.4, ep 11: 43.5 vs 47.2). The cube xy shift is slightly smaller in the target. That fits a cube that resists rotation and sliding more, which would be a heavier cube or higher table friction. If the cube were heavier, the arm should rise more slowly while carrying it, because the impedance controller tracks with a fixed stiffness and gravity compensation covers only the arm. I'll compare eef height and joint speed after lift onset in the clean episodes, in train and target. A lower or slower eef in the target would support mass. No difference would argue against mass and leave friction.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
F = OBS_FIELDS
ep_ok = [e for e in range(20) if e not in (0, 6, 8, 15, 16, 18)]
def first(c):
    i = np.where(c > 0.84)[0]
    return i[0] if len(i) else -1
tl_tr = {e: first(TR_O[e, :, 2]) for e in ep_ok}
tl_tg = {e: first(TG_O[e, :, 2]) for e in ep_ok}
print("lift onset tr/tg", [(e, tl_tr[e], tl_tg[e]) for e in ep_ok])
offs = [0, 5, 10, 20, 30, 40, 60, 100]
print("eef z (cm above eef z at lift onset) mean over episodes, train | target")
ez_tr, ez_tg, jv_tr, jv_tg, ja_tr, ja_tg, a_tr, a_tg = [], [], [], [], [], [], [], []
for o in offs:
    a, b, c, d, f, g, h, k = [], [], [], [], [], [], [], []
    for e in ep_ok:
        t1, t2 = tl_tr[e], tl_tg[e]
        a.append((TR_O[e, t1+o, 47:48][0] if False else TR_O[e, t1+o, F['eef_pos']][2]) - TR_O[e, t1, F['eef_pos']][2])
        b.append(TG_O[e, t2+o, F['eef_pos']][2] - TG_O[e, t2, F['eef_pos']][2])
        c.append(np.linalg.norm(TR_O[e, t1+o, F['joint_vel']])); d.append(np.linalg.norm(TG_O[e, t2+o, F['joint_vel']]))
        f.append(np.linalg.norm(TR_O[e, t1+o, F['joint_acc']])); g.append(np.linalg.norm(TG_O[e, t2+o, F['joint_acc']]))
        h.append(np.abs(TR_A[e, t1+o, :7]).mean()); k.append(np.abs(TG_A[e, t2+o, :7]).mean())
    ez_tr.append(np.mean(a)*100); ez_tg.append(np.mean(b)*100)
    jv_tr.append(np.mean(c)); jv_tg.append(np.mean(d)); ja_tr.append(np.mean(f)); ja_tg.append(np.mean(g))
    a_tr.append(np.mean(h)); a_tg.append(np.mean(k))
print("offs   ", np.array(offs))
print("ez tr  ", np.array(ez_tr)); print("ez tg  ", np.array(ez_tg))
print("jv tr  ", np.array(jv_tr)); print("jv tg  ", np.array(jv_tg))
print("ja tr  ", np.array(ja_tr)); print("ja tg  ", np.array(ja_tg))
print("|a| tr ", np.array(a_tr)); print("|a| tg ", np.array(a_tg))
# per-episode eef rise at +40 (cm)
print("per-episode rise at +40 tr, tg:", [(e, round(100*(TR_O[e, tl_tr[e]+40, F['eef_pos']][2]-TR_O[e, tl_tr[e], F['eef_pos']][2]),1), round(100*(TG_O[e, tl_tg[e]+40, F['eef_pos']][2]-TG_O[e, tl_tg[e], F['eef_pos']][2]),1)) for e in ep_ok])
```