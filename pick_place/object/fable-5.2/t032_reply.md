HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower); the policy closes its fingers on a timed, velocity-driven schedule with almost no dependence on hand height relative to the carton, so on the short carton it clamps the gable; the repair must make the close decision respect the carton top.

The final gate passes the static checks: reusing the two units alone changes arm actions by 0.008-0.012 on average and flips 0.3-0.5% of gripper signs; with the gate, holding and carrying are unchanged (close fraction 0.90→0.89, 0.82→0.82 in training; 0.88→0.87, 0.87→0.87 in target), premature closing before contact drops from 0.65 to 0.13 in target, the gate variable is negative in 99% of holding states and in essentially all lifted states, and the commanded descent is unchanged. Before saving I want to check one dynamic risk of a longer open-fingered descent: during the approach the wrist joint 6 action is saturated at +1, so the gripper keeps rotating about its axis; if the grasp were delayed by 15-30 steps the finger orientation at contact would differ. I will look at how joint 6 behaves in recorded episodes with long delays between first close and contact, and at the range of joint 6 values and finger orientation relative to the carton at contact in successful grasps.

```python
def yaw_rel(o):
    # angle of finger closing axis (gripper y axis) relative to carton faces, modulo 90 deg
    Rg = Rot.from_quat(o[52:56]).as_matrix(); Rm = Rot.from_quat(o[10:14]).as_matrix()
    y = Rg[:, 1]; ang_g = np.degrees(np.arctan2(y[1], y[0])); xm = Rm[:, 0]; ang_m = np.degrees(np.arctan2(xm[1], xm[0]))
    return (ang_g - ang_m) % 90
print('TARGET: seed succ | fc contact delay | q6 at fc, at contact | a6 mean between | rel yaw (mod 90) at contact | q5 at contact')
for e in range(20):
    r = contact_stats(obs_tg, act_tg, e); tc = int(r[0]); f = fc_tg[e]
    a6 = clipa(act_tg[e, f:tc + 1, 6]).mean() if tc > f else np.nan
    print(f' {seeds[e]:2d} {int(tg["success"][e])} | {f:3d} {tc:3d} {tc - f:3d} | {obs_tg[e, f, 20]:.2f} {obs_tg[e, tc, 20]:.2f} | {a6:+.2f} | {yaw_rel(obs_tg[e, tc]):5.1f} | {obs_tg[e, tc, 19]:.2f}')
Q6c = []; Yc = []; Sc = []
for e in range(100):
    r = contact_stats(obs_tr, act_tr, e); tc = int(r[0]); Q6c.append(obs_tr[e, tc, 20]); Yc.append(yaw_rel(obs_tr[e, tc])); Sc.append(tr['success'][e])
Q6c, Yc, Sc = np.array(Q6c), np.array(Yc), np.array(Sc) > 0
print('TRAIN q6 at contact pcts [0,5,25,50,75,95,100]:', np.percentile(Q6c, [0, 5, 25, 50, 75, 95, 100]).round(2))
for lo, hi in [(-1, 0.6), (0.6, 0.9), (0.9, 1.2), (1.2, 1.5), (1.5, 3)]:
    m = (Q6c >= lo) & (Q6c < hi); print(f'   q6 in [{lo},{hi}): n {m.sum():2d} success {Sc[m].mean() if m.sum() else float("nan"):.2f}')
for lo, hi in [(0, 15), (15, 30), (30, 45), (45, 60), (60, 75), (75, 90)]:
    m = (Yc >= lo) & (Yc < hi); print(f'   rel yaw mod 90 in [{lo},{hi}): n {m.sum():2d} success {Sc[m].mean() if m.sum() else float("nan"):.2f}')
# joint 6 behaviour in aligned pre-contact states: a6 as function of q6
q6a = Aall[:, 20]; a6a = clipa(raw_out(f32(orig), Aall.astype(np.float32))[:, 6])
for lo, hi in [(-1, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0)]:
    m = (q6a >= lo) & (q6a < hi); print(f'   aligned states q6 in [{lo},{hi}): n {m.sum():4d} mean a6 {a6a[m].mean() if m.sum() else float("nan"):+.2f}')
```