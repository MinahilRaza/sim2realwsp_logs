HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower); the policy closes its fingers on a timed, velocity-driven schedule with almost no dependence on hand height relative to the carton, so on the short carton it clamps the gable; the saved edit adds the missing dependence as a size-aware close gate.

The edit is saved and the stated check passes from the saved weights: close fraction 0 above 4.5 cm, 0.46 at 4.0 cm and original at 3.5 cm and below for the target carton; in the recorded target episodes the closings that led to the ten gable contacts are suppressed (8→0, 6→0, 6→0, 10→3, 5→0, 7→0, 2→0, 5→0, 7→0) and those that led to the ten good grasps are kept (6 of 7, 2 of 2, 8 of 8, 7 of 7, 6 of 6, …). The remaining risk is dynamic: during the longer open-fingered descent the hand must stay horizontally aligned with the carton. The averaged commanded motion of aligned states showed a horizontal component, so I will now test whether the horizontal position is under feedback: displace open-finger aligned states horizontally by ±1-2 cm at the gate height and see whether the commanded horizontal motion is restoring and where its zero is relative to the carton.

```python
def horiz_feedback(X, h=0.05, label=''):
    Xo = open_fingers(X); d = np.zeros((len(Xo), 3)); d[:, 2] = h - (Xo[:, 51] - Xo[:, 9])
    X1, _, _ = displace(Xo, d)
    # horizontal unit vectors: along gripper x-axis projected to horizontal (approach direction) and perpendicular
    Rg = Rot.from_quat(X1[:, 52:56]).as_matrix(); gx = Rg[:, :, 0].copy(); gx[:, 2] = 0; gx /= np.linalg.norm(gx, axis=1, keepdims=True)
    gy = np.stack([-gx[:, 1], gx[:, 0], np.zeros(len(gx))], 1)
    print(label, f'(height {h}) n={len(X1)}; base rel (gripper frame) mean {X1[:, 0:3].mean(0).round(3)}')
    for nm, ax in [('along gripper-x (horizontal)', gx), ('perpendicular', gy)]:
        line = f'   displace {nm}: '
        for dd in [-0.02, -0.01, 0.0, 0.01, 0.02]:
            X2, _, _ = displace(X1, ax * dd); o = raw_out(f32(orig), X2.astype(np.float32)); c = cart_cmd(X2, o) * 1000
            line += f'[{dd:+.2f}: along {np.einsum("ni,ni->n", c, ax).mean():+5.1f}, perp {np.einsum("ni,ni->n", c, gy if nm.startswith("along") else gx).mean():+5.1f}, dz {c[:, 2].mean():+5.1f}, rel_x {X2[:, 0].mean():+.3f} rel_y {X2[:, 1].mean():+.3f}] '
        print(line)
# use states shortly after the first close command (hand has arrived): target fc+2..fc+10 pre-contact, and train
def arrived_states(obs, act, fc, lo=2, hi=10):
    X = []
    for e in range(obs.shape[0]):
        r = contact_stats(obs, act, e); tc = int(r[0]) if r is not None else 500
        for t in range(fc[e] + lo, min(fc[e] + hi, tc - 1)):
            X.append(obs[e, t])
    return np.array(X)
Rtg = arrived_states(obs_tg, act_tg, fc_tg); Rtr = arrived_states(obs_tr, act_tr, fc_tr)
horiz_feedback(Rtg, 0.05, 'TARGET arrived states'); horiz_feedback(Rtg, 0.04, 'TARGET arrived states'); horiz_feedback(Rtr, 0.05, 'TRAIN arrived states')
# actual recorded hand motion relative to carton between first close and contact in target (per step, world frame)
dr = []
for e in range(20):
    r = contact_stats(obs_tg, act_tg, e); tc = int(r[0]); f = fc_tg[e]
    if tc - f >= 8:
        p0 = obs_tg[e, f + 2, 49:52]; p1 = obs_tg[e, tc - 1, 49:52]; dr.append(np.r_[(p1 - p0) * 1000, tc - 1 - f - 2, obs_tg[e, tc - 1, 0:2] * 1000])
dr = np.array(dr); print('recorded target: hand displacement (mm) between first close+2 and contact-1: mean |dx| %.1f |dy| %.1f dz %.1f over mean %.1f steps; rel_x, rel_y at contact-1 (mm): mean %.1f %.1f std %.1f %.1f' % (np.abs(dr[:, 0]).mean(), np.abs(dr[:, 1]).mean(), dr[:, 2].mean(), dr[:, 3].mean(), dr[:, 4].mean(), dr[:, 5].mean(), dr[:, 4].std(), dr[:, 5].std()))
```