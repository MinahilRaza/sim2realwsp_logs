HYPOTHESIS: The target gripper squeezes more weakly (fingers settle wider, cubes rotate less, marginal corner or tilted grasps slip), and the policy's jittery gripper command in hold makes it worse, because every negative a7 step reduces the integrated finger target by 0.2.

Run 86 ruled out a heavier cube: after lift onset, the eef rise (2.0 vs 2.2 cm), joint speed and action magnitude are essentially the same in both environments. So the lift dynamics are unchanged, and the difference is at the pads: wider settling fingers and less cube rotation, which fits a weaker normal force. In robosuite the gripper command is integrated (c = clip(c + 0.2*sign(a7), -1, 1)) and the finger force is proportional to the distance between the finger target and its position. A couple of negative a7 steps in hold would therefore cut the squeeze a lot. My earlier note found 11 of 17 drops had saturated commands, so 6 of 17 could involve dips. Now I will rebuild c(t) for all train and target episodes and check, in the hold window after lift onset, how often a7 is negative, how low c gets, and whether low c precedes drops (cube z falling back under 0.835). If dips precede drops, a bias keeping a7 positive during hold is a data-based fix. If they do not, I drop this branch.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def c_traj(A):
    c = np.zeros(A.shape[0]); out = np.zeros(A.shape[0])
    cc = -1.0
    for t in range(A.shape[0]):
        cc = np.clip(cc + 0.2*np.sign(A[t, 7]), -1, 1)
        out[t] = cc
    return out
def analyse(O, A, label):
    rows = []
    for e in range(O.shape[0]):
        cz = O[e, :, 2]
        idx = np.where(cz > 0.84)[0]
        if len(idx) == 0:
            continue
        t0 = idx[0]
        w = slice(t0+5, min(t0+85, 500))
        c = c_traj(A[e])
        a7 = A[e, w, 7]
        dropped = (cz[w] < 0.832).any()
        # find drop time
        td = np.where(cz[w] < 0.832)[0]
        td = td[0] if len(td) else -1
        # c min in the 12 steps before the drop (or entire window if no drop)
        if td >= 0:
            seg = c[t0+5+max(td-12,0): t0+5+td+1]
        else:
            seg = c[w]
        rows.append((e, t0, (a7 < 0).mean(), c[w].min(), c[w].mean(), dropped, seg.min()))
    R = np.array([(r[2], r[3], r[4], float(r[5]), r[6]) for r in rows])
    print(label, "n lifted", len(rows), "drop rate", R[:,3].mean())
    print("  frac a7<0 in hold: all", R[:,0].mean(), "| dropped", R[R[:,3]==1,0].mean() if (R[:,3]==1).any() else None, "| nodrop", R[R[:,3]==0,0].mean())
    print("  min c in window: dropped", R[R[:,3]==1,1].mean() if (R[:,3]==1).any() else None, "| nodrop", R[R[:,3]==0,1].mean())
    print("  min c in 12 steps before drop (or whole window if no drop): dropped", R[R[:,3]==1,4].mean() if (R[:,3]==1).any() else None, "| nodrop", R[R[:,3]==0,4].mean())
    print("  fraction with min c<0.99 | dropped", (R[R[:,3]==1,4] < 0.99).mean() if (R[:,3]==1).any() else None, " nodrop", (R[R[:,3]==0,4] < 0.99).mean())
    return rows
rt = analyse(TR_O, TR_A, "TRAIN")
rg = analyse(TG_O, TG_A, "TARGET")
print("target per-episode (e, t0, frac a7<0, min c, mean c, dropped, seg min c):")
for r in rg: print(tuple(np.round(r, 2)))
```