HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback, passed to the arm by the robot's 0.2 s look-ahead and held for five steps at a time, has a loop gain above 1 and produces the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The unit-level breakdown shows both pathways are spread across the first layer, with no small set of units responsible. For the velocity differencing, the top 10 units carry only 9-15% of the strength and the top 100 about 50-64%; averaging the frame columns in just the top 30 units reduces the per-frame gains only partly (for example the newest-frame gain of the wrist roll output from -0.235 to -0.156). The body pitch and roll reading is similar: the top 10 units carry 11-12% and the top 150 about two thirds. So the right level for the edit is the input columns of `W0`, which act on all units at once, and a unit-level edit would have been incomplete. One risk I have not examined is the path during the reach: a rollout that ends in contact is a failure and neither closed loop models contact. Next I will compare the reach paths of the original and saved policies in the training-side model over the 100 goals, using the minimum fingertip and wrist height above the ground and their minimum distance to the body's centre line, to see whether the edit brings the arm closer to the body or ground than the original does.

```python
def sim_train_traj(Wd, TGT, Q0, AH0, F1X, steps=250, delay=2, arx=ARX):
    """Training-side model without noise, returning joint trajectories [steps, N, 6]."""
    N = len(Q0); q = Q0.copy(); qd = np.zeros((N, 6)); rq = Q0.copy(); rv = np.zeros((N, 6)); ah = AH0.reshape(N, 10, 9).copy(); desired = Q0.copy()
    buf = np.tile(desired[:, None, :], (1, delay + 1, 1)); gate = GateB(N); frames = None; e1 = np.zeros((N, 6)); e2 = np.zeros((N, 6)); dr1 = np.zeros((N, 6)); Ql = []
    base = np.tile(np.r_[np.zeros(6), [0, 0, -1.0], [0, 0, 0.52]], (N, 1))
    for t in range(steps):
        frame, dist_m = make_frame(q, qd, F1X, TGT)
        frames = np.tile(frame[:, None, :], (1, 6, 1)) if frames is None else np.concatenate([frames[:, 1:], frame[:, None, :]], 1)
        raw = np.clip(fwd_batch(Wd, build_obs(base, frames, ah)), -3, 3)
        applied = gate.apply(raw, dist_m, np.abs(rv).max(1))
        desired = 0.5*desired + 0.5*(CENTER + np.clip(applied[:, :6], -1, 1)*HALF)
        buf = np.concatenate([desired[:, None, :], buf[:, :-1]], 1); goal = np.clip(buf[:, delay], LO, HI)
        rq_new, rv = ref_advance(rq, rv, goal, 0.02); dr = rq_new - rq
        e_new = arx[:, 0]*e1 + arx[:, 1]*e2 + arx[:, 2]*dr + arx[:, 3]*dr1
        q_new = rq_new + e_new; qd = (q_new - q)/0.02; q = q_new; rq = rq_new; e2 = e1; e1 = e_new; dr1 = dr
        Ql.append(q.copy()); ah = np.concatenate([ah[:, 1:], raw[:, None, :]], 1)
    return np.array(Ql)

def link_points(q6, f1x):
    """Fingertip and wrist (wr0 joint origin) positions in the body frame."""
    q7 = np.concatenate([q6, np.broadcast_to(np.asarray(f1x)[None, :, None], q6.shape[:2] + (1,))], -1)
    tip, _ = fk(q7)
    Rm = np.broadcast_to(np.eye(3), (*q7.shape[:-1], 3, 3)).copy(); p = np.zeros((*q7.shape[:-1], 3))
    for i, ax in enumerate(AXES[:5]):
        p = p + (Rm @ ORIG[i][:, None])[..., 0]; Rm = Rm @ rot(q7[..., i], ax)
    return tip, p
def clearance(Ql, f1x):
    tip, wr = link_points(Ql, f1x); out = {}
    for nm, P in [('tip', tip), ('wrist', wr)]:
        height = P[..., 2] + 0.52
        xc = np.clip(P[..., 0], -0.45, 0.25)                      # body centre line from the rear to just behind the arm base
        dbody = np.sqrt((P[..., 0] - xc)**2 + P[..., 1]**2 + P[..., 2]**2)
        out[nm + '_height'] = height.min(0); out[nm + '_body'] = dbody.min(0)
    return out
t0 = time.time()
Qo = sim_train_traj(Wn, TGT_tr, Q0_tr, AH0_tr, F1_tr); Qe = sim_train_traj(Wsaved, TGT_tr, Q0_tr, AH0_tr, F1_tr)
co = clearance(Qo, F1_tr); ce = clearance(Qe, F1_tr)
print('Reach paths in the training-side model (first 5 s, 100 goals): minimum clearances, original vs saved policy')
for key in ['tip_height', 'wrist_height', 'tip_body', 'wrist_body']:
    d = ce[key] - co[key]
    print(f'  {key:13s} original min {co[key].min():.3f} p5 {np.percentile(co[key], 5):.3f} | saved min {ce[key].min():.3f} p5 {np.percentile(ce[key], 5):.3f} | '
          f'change per goal: median {np.median(d):+.3f}, worst {d.min():+.3f}; goals with >3 cm less clearance: {(d < -0.03).sum()}')
dq = np.abs(Qe - Qo); print('  joint path difference saved vs original: max over time per goal, median %.2f rad, p90 %.2f rad; at 5 s median %.3f rad' % (np.median(dq.max((0, 2))), np.percentile(dq.max((0, 2)), 90), np.median(dq[-1].max(1))))
print('  recorded contact rollout (training k=66), goal', np.round(R['goal'][66], 2), ': model min tip-body distance original %.3f, saved %.3f; tip height %.3f / %.3f' % (co['tip_body'][66], ce['tip_body'][66], co['tip_height'][66], ce['tip_height'][66]))
print('time %.0f s' % (time.time() - t0))
```