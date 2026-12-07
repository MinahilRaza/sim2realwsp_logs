HYPOTHESIS: the handle is harder to turn in the target (higher handle-joint friction/damping or stiffer latch), so the weak joint impedance controller (kp 50) stalls against it: in failing episodes the eef stops at a fixed offset (~2 cm) from the handle while the policy keeps commanding motion, and the handle stalls at 0.2–0.9 rad.

In target ep5, from step 60 on, the eef sits frozen at handle_to_eef ≈ (0.021, −0.022, 0.017) m and the handle angle is flat at ~0.19 rad although the policy keeps commanding large joint targets (a[2] ≈ −0.7 for 100 steps): the arm is blocked by contact and the controller's tracking force (kp·0.05·|a| ≈ 1–2 Nm) is too small to overcome the resistance. In training the same push turns the handle steadily. Also the fingers in target are asymmetric (0.019/−0.038), i.e. one finger is jammed. I will now quantify this across all 20 matched episodes: handle angular velocity versus eef vertical velocity during the turning phase, and the joint tracking error (commanded target vs. achieved joint motion) — if the target shows systematically larger tracking error at the same commands during handle contact, the resistance is higher; if the handle moves less per unit eef motion, the grip slips instead.

```python
def turning_stats(o, a, e):
    hq = fld(o[e], 'handle_qpos')[:, 0]
    eef = fld(o[e], 'eef_pos'); jp = fld(o[e], 'joint_pos'); jv = fld(o[e], 'joint_vel')
    d = np.linalg.norm(fld(o[e], 'handle_to_eef_pos'), axis=-1)
    # turning phase: contact (d<0.04) and handle between 0.05 and 1.5
    m = (d[:-1] < 0.045) & (hq[:-1] > 0.05) & (hq[:-1] < 1.5)
    if m.sum() < 3: return None
    dh = np.diff(hq)[m]; dz = np.diff(eef[:, 2])[m]
    # commanded joint delta vs achieved joint delta (next step)
    cmd = 0.05 * a[e][:-1][m]; ach = np.diff(jp, axis=0)[m]
    ratio = (ach * cmd).sum(0) / (cmd**2).sum(0)   # per-joint tracking gain
    return dict(n=m.sum(), dh_mean=dh.mean(), dz_mean=dz.mean(), dh_per_dz=dh.sum()/(dz.sum()+1e-9), track=ratio.round(2))
for e in range(20):
    s1 = turning_stats(otr, atr, e); s2 = turning_stats(otg, atg, e)
    f = lambda s: 'None' if s is None else f"n{s['n']:3d} dh/step {s['dh_mean']:.4f} dz/step {s['dz_mean']:+.5f} track {s['track'][:4]}"
    print(e, 'TR', f(s1)); print(e, 'TG', f(s2))
```