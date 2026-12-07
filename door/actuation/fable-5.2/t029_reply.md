HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50; with only 60% of the training force on the unsaturated load-carrying joints the gripper slides on the handle instead of pushing it, the posture reaches the end of the policy's posture schedule while the handle is still near 1.09 rad, and it ends in a friction-locked stall; the delay additionally leaves the wrist velocity loops marginal, which limits where gain can be restored.

The comparison across phases favours the variant that scales rows 0, 1, 2, 3 and 5 by the response ratio 1.539 and reduces the reading of the two wrist velocities. With a wrist factor of 0.6 the velocity-type root is below the recorded target in every phase (approach 0.93 vs 0.94, turn 0.89 vs 0.96, pull 0.90 vs 0.95, hold 0.86 vs 0.88) and the share of unstable states drops (7% and 11% against 12% and 28%); with 0.81 it is about equal to the recorded target. Including row 4 or row 6 makes the approach and turn worse (20% and 41% of approach states unstable), so they stay unscaled; the forearm roll is displaced by only 0.036 rad at the stall, so little is lost. A natural single value for the wrist factor is 1/1.539 = 0.65, which leaves the wrist-velocity feedback into the rescaled rows unchanged in absolute terms and lies between the two tested values. One doubt remains about force balance: joints 1 and 3 stay capped at 60% stiffness while joints 0, 2 and 5 are restored. To see which joints actually push the handle, I will use the exact kinematics: estimate the direction in which the handle point moves per radian of handle angle from the recordings, and project each joint's end-effector motion onto it at turn and stall postures.

```python
def geo_jac(q, eps=1e-6):
    J = np.zeros((3, 7))
    def p(qq):
        T = fk_flange(qq); return base + T[:3, 3] + T[:3, :3] @ tool
    for j in range(7):
        d = np.zeros(7); d[j] = eps
        J[:, j] = (p(q + d) - p(q - d)) / (2 * eps)
    return J

# direction of handle-point motion per rad of handle angle and per rad of hinge angle, per episode (contact phase)
def handle_tangents(D, e):
    o = D['obs'][e]; m = (np.abs(o[:, 13]) > 0.05)
    X = np.c_[o[m, 13], o[m, 6], np.ones(m.sum())]; Y = o[m, 3:6]
    c, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = np.sqrt(((X @ c - Y) ** 2).mean())
    return c[0], c[1], res

print('episode | outcome | d(handle_pos)/d(handle angle) (m/rad) | d(handle_pos)/d(hinge) (m/rad) | fit rms (m)')
for e in (0, 6, 2, 4):
    th, td, res = handle_tangents(tg, e)
    print(e, 'S' if tg['success'][e] else 'F', th.round(3), td.round(3), round(res, 4))

# local tangent of the handle point at a given handle angle: finite difference of handle_pos vs handle angle within the turn
def local_tangent(D, e, lo, hi):
    o = D['obs'][e]; m = (o[:, 13] > lo) & (o[:, 13] < hi) & (o[:, 6] < 0.08)
    if m.sum() < 5: return None
    X = np.c_[o[m, 13], o[m, 6], np.ones(m.sum())]; c, *_ = np.linalg.lstsq(X, o[m, 3:6], rcond=None)
    return c[0]

print('\nProjection of each joint\'s end-effector motion on the handle tangent, r_j = t_hat . J_p[:, j]  (m/rad), at handle 0.9-1.09')
for label, D, eps in (('train', tr, fail_tg + succ_tg), ('target success', tg, succ_tg), ('target failure', tg, fail_tg)):
    R = []; TH = []
    for e in eps:
        t = local_tangent(D, e, 0.85, 1.09)
        if t is None: continue
        that = t / np.linalg.norm(t)
        o = D['obs'][e]; m = (o[:, 13] > 0.85) & (o[:, 13] < 1.09) & (o[:, 6] < 0.08)
        qm = o[m, 14:21].mean(0)
        R.append(that @ geo_jac(qm)); TH.append(np.r_[that, np.linalg.norm(t)])
    print(f'{label:15s} tangent dir + radius {np.mean(TH, 0).round(3)}  r_j {np.mean(R, 0).round(3)}')
# at the stall posture
R = []
for e in fail_tg:
    t = local_tangent(tg, e, 0.85, 1.2); that = t / np.linalg.norm(t)
    R.append(that @ geo_jac(tg['obs'][e, 400, 14:21]))
print('target stall posture: r_j', np.mean(R, 0).round(3))
print('stall commands (clipped)', tg['actions'][fail_tg, 300:, :7].mean((0, 1)).round(2))
```