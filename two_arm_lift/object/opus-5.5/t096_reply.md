HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down, and the heavy pot does not slide, so the gripper parks; separately, the hold height is marginal.

The built network WG matches the ideal gate well in the surrogate: P(no wedge on either arm) is 0.745 versus 0.752 in the target and 0.832 versus 0.837 in training, and its hold-command bias relative to the ideal is only 1-3 mm/step. The run also exposed a real problem: the ideal gate is on in 12-50% of recorded hold states. The handle position is the centre of a 9 cm loop, so the policy may grasp bars of the loop that lie well inside my 13.4 cm "over the pot" radius. A gate that fires while holding would alter the lift, so the radius and height thresholds must exclude real grasp poses. I'll measure where the grip site sits in pot coordinates during recorded grasps in both environments: offset from the handle centre, radial distance from the pot centre, height relative to the handle, and where the stalls sit. That decides whether a separating boundary exists. If grasps cluster at the inner bar near the stall position, a purely radial gate cannot separate them, and I'd add the "gripper open" condition back.

```python
def grasp_geom(Oarr, D, r, tmin=60):
    rows_ = []
    for e in range(len(Oarr)):
        ph_ = D['phases'][e]; m__ = ph_[:, 2+r].copy(); m__[:tmin] = False
        if m__.sum() == 0: continue
        O_ = Oarr[e][m__]
        R_ = potframe(O_, r); ep = O_[:, cs[r][3]]; p = O_[:, :3]; hz = O_[:, sl('handle%d_xpos'%r)][:, 2]
        rh_ = np.linalg.norm((ep - p)[:, :2], axis=1); rho_ = hz - p[:, 2] + RHO_OFF
        g_ = O_[:, sl('robot%d_gripper_qpos'%r)][:, 0]
        rows_.append(np.c_[R_*100, rh_*100, rho_*100, g_*100])
    return np.concatenate(rows_)
for nm_, Oarr, D in [('TRAIN', Otr, tr), ('TARGET', Otg, tg)]:
    for r in (0,1):
        G_ = grasp_geom(Oarr, D, r)
        q_ = np.percentile(G_, [5, 25, 50, 75, 95], axis=0)
        print(f"{nm_} r{r} grasped states n={len(G_)} (cols: out, side, up rel handle cm | rh cm | rho cm | grip qpos cm)")
        for qq_, row in zip([5,25,50,75,95], q_): print(f"   p{qq_:2d}: {np.round(row,1)}")
        print(f"   frac rh<rho {np.mean(G_[:,3] < G_[:,4]):.2f}; frac gripper qpos>3cm {np.mean(G_[:,5]>3):.3f}")
```