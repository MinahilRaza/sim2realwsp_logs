HYPOTHESIS: the handle is harder to turn in the target (higher handle-joint friction/damping or stiffer latch), so the weak joint impedance controller stalls against it and the handle stalls short of latch release in some episodes.

Just a shape bug (gripper action included). Fixing and rerunning the same analysis.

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