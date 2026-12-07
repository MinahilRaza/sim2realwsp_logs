HYPOTHESIS: the handle is harder to turn in the target (higher handle-joint friction/damping or stiffer latch), so the weak joint impedance controller stalls against it and the handle stalls short of latch release in some episodes.

The last run failed only because of a shape bug (I multiplied the 7-joint deltas by the 8-dim action including the gripper), so it produced no information. The idea is unchanged: during the handle-turning phase (eef within 4.5 cm of the handle, handle angle between 0.05 and 1.5 rad), I compare per step how much the handle turns (dh/step), how much the eef descends (dz/step), and the per-joint tracking gain (achieved joint delta projected onto the commanded delta, 0.05·a). If the target shows a systematically lower tracking gain and smaller handle motion per step at similar commands, the arm is being physically blocked by higher handle resistance (confirms the hypothesis); if the tracking gain is similar but the handle turns less per unit eef motion, the contact slips instead (refutes it in favour of a friction/geometry change).

```python
def turning_stats(o, a, e):
    hq = fld(o[e], 'handle_qpos')[:, 0]
    eef = fld(o[e], 'eef_pos'); jp = fld(o[e], 'joint_pos')
    d = np.linalg.norm(fld(o[e], 'handle_to_eef_pos'), axis=-1)
    m = (d[:-1] < 0.045) & (hq[:-1] > 0.05) & (hq[:-1] < 1.5)
    if m.sum() < 3: return None
    dh = np.diff(hq)[m]; dz = np.diff(eef[:, 2])[m]
    cmd = 0.05 * a[e][:-1, :7][m]; ach = np.diff(jp, axis=0)[m]
    ratio = (ach * cmd).sum(0) / (cmd**2).sum(0)
    return dict(n=m.sum(), dh_mean=dh.mean(), dz_mean=dz.mean(), track=ratio.round(2))
f = lambda s: 'None' if s is None else f"n{s['n']:3d} dh/step {s['dh_mean']:.4f} dz/step {s['dz_mean']:+.5f} track {s['track']}"
for e in range(20):
    print(e, 'TR', f(turning_stats(otr, atr, e))); print(e, 'TG', f(turning_stats(otg, atg, e)))
```