HYPOTHESIS: The target pot is ~20% larger and heavier (bar/rim/wall 2.8 cm higher, 1.4 cm further out relative to the robots). The policy's far approach is a feedforward "lean forward" motion (shoulder joint 2 saturated: toward the robot and down at ~1:1 realized), tuned to start 8 cm above the bar. In the target it starts only 5.4 cm above and 1.4 cm further from alignment, so it reaches rim level before the inner finger has cleared the wall, and wedges. No perceptual remap fixes this, because the policy has no far-phase vertical feedback; it only gates descent proprioceptively at ~1.5-3 cm above the bar.

Run 66 shows that in this arm configuration both retracting and descending come from the same saturated shoulder command, while joints 4 and 6 pull away and up. Weakening the shoulder (s=0.2) improves the retract:descent ratio from 0.85 to 1.42, but slows everything and still falls short of the ~2 needed. So the policy lacks a behaviour it never needed in training: keep clearance above the rim while retracting. The fix must add that, which makes it a gated "clearance" correction (the fallback category).

Before investing in a weight implementation, I will test the concept with an ideal Cartesian clearance term in the surrogate. While the grip site is within 3 cm of the bar's height, still more than 2.5 cm short of alignment, and the gripper is open, add an upward command proportional to the clearance deficit; otherwise leave the policy untouched. If this lets the policy's own retract carry the eef to crossing-out ≥ −2 cm in most of the 100 target starts, with a normal pose at t=40-60, the concept is worth implementing. If retract stalls at height, it is refuted.

```python
def make_clearance_tf(K=1.0, zc=0.03, oc=-0.025, vmax=0.03, need_open=True):
    def f(O, a):
        a = a.copy()
        for r in (0,1):
            R = potframe(O, r); g = O[:, sl('robot%d_gripper_qpos'%r)][:, 0]
            act = (R[:, 0] < oc) & (R[:, 2] < zc + 0.02)
            if need_open: act &= (g > 0.025)
            vadd = np.clip(K*(zc - R[:, 2]), 0, vmax) * act      # commanded up offset (m per step)
            q = O[:, cs[r][0]]; J = jac6(q, r)
            dv6 = np.zeros((len(O), 6)); dv6[:, 2] = vadd
            a[:, 8*r:8*r+7] = np.clip(a[:, 8*r:8*r+7] + np.einsum('nij,nj->ni', np.linalg.pinv(J), dv6)/0.05, -1, 1)
        return a
    return f
def summarize2(name, TR, AC):
    s = f"{name:26s}"
    for r in (0,1):
        oc_, first, R = approach_metrics(TR, r, thr=0.02)
        aligned = np.array([np.argmax((R[e, :, 0] > -0.02) & (np.abs(R[e, :, 1]) < 0.04) & (R[e, :, 2] < 0.01)) if ((R[e, :, 0] > -0.02) & (np.abs(R[e, :, 1]) < 0.04) & (R[e, :, 2] < 0.01)).any() else -1 for e in range(len(R))])
        s += f"| r{r} cross {np.nanmedian(oc_)*100:5.1f} ok(>-2.5) {np.mean(oc_ > -0.025):.2f} grasp-pose reached {np.mean(aligned>=0):.2f} at t~{int(np.median(aligned[aligned>=0])) if (aligned>=0).any() else -1} t60 {np.round(np.median(R[:,60],0)*100,1)} "
    print(s)
for nm, kw in [('none', None), ('clr K1 zc3', dict(K=1.0, zc=0.03)), ('clr K2 zc3', dict(K=2.0, zc=0.03)), ('clr K1 zc3.5', dict(K=1.0, zc=0.035))]:
    for gnm, O0 in [('TGT', O0_tg), ('TRAIN', O0_tr)]:
        TR, AC = surrogate_t(Wo, O0, T=61, act_tf=make_clearance_tf(**kw) if kw else None)
        summarize2(f"{nm} {gnm}", TR, AC)
```