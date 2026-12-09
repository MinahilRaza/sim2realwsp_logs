HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the arm pathway reads the measured body pose and holds the fingertip 0.03-0.07 m off the goal until the body reaches the pose the policy commands, which never happens with the body frozen.

The static interventions separate the candidates clearly. Scaling the error input helps only modestly (0.044 m becomes 0.027 at x2 and 0.020 at x3), so a weak error gain is not the main reason. Setting the body entries of the action history to nominal makes the hold error worse (0.038 to 0.077 m). Setting the measured body pose and gravity inputs to the pose the policy is commanding cuts the hold error to 0.009-0.022 m for nine of ten goals and from 0.073 to 0.034 m for goal 0. So the arm's hold point depends on the gap between the commanded and the measured body pose: the arm aims where the goal would be after the body finishes moving. That is one static test with an all-or-nothing intervention, so next I will check it is a graded dependence on that gap: move the body pose inputs a fraction of the way from nominal to the commanded pose (0, 0.5, 1, 1.5) and do so for pitch, roll and height separately. A minimum near the full commanded pose across goals would confirm the anticipation reading; a minimum elsewhere or a single dominant component would change which inputs to edit.

```python
def static_obs3(q6, target_b, a9, f1x=0.0, lam=(0.0, 0.0, 0.0), clip_cmd=True):
    """Body pose inputs = nominal + lam * (commanded - nominal), per component (pitch, roll, height)."""
    q7 = np.r_[q6, f1x]; tip, _ = fk(q7)
    frame = np.r_[q7 - DEFQ, np.zeros(7), target_b, 5.0*(np.asarray(target_b) - tip), np.zeros(3)]
    ab = np.clip(a9[6:9], -1, 1) if clip_cmd else np.array(a9[6:9], float)
    p = lam[0]*ab[0]*0.18; r = lam[1]*ab[1]*0.20; h = 0.52 + lam[2]*((0.35 + 0.5*(ab[2] + 1.0)*0.17) - 0.52)
    g = np.array([np.sin(p), -np.sin(r)*np.cos(p), -np.cos(r)*np.cos(p)])
    return np.r_[np.zeros(6), g, [p, r, h], np.tile(frame, 6), np.tile(a9, 10)].astype(np.float32)

def fixed_point3(Wd, target_b, q0, a0, iters=500, alpha=0.15, **kw):
    q = np.array(q0, float); a = np.array(a0, float)
    for it in range(iters):
        a = np.clip(act_of(Wd, static_obs3(q, target_b, a, **kw)[None])[0], -3, 3)
        dq = np.clip(CENTER + np.clip(a[:6], -1, 1)*HALF, LO, HI) - q
        q = q + alpha*dq
    tip, _ = fk(np.r_[q, kw.get('f1x', 0.0)])
    return q, a, np.asarray(target_b) - tip, np.abs(dq).max()

HOLD = {}
for k in range(100):
    n = LR[k]
    HOLD[k] = dict(q=R['arm_q'][k, n-50:n].mean(0).astype(float), a=R['actions'][k, n-50:n].mean(0).astype(float),
                   tgt=R['obs'][k, n-50:n, b5+14:b5+17].mean(0).astype(float), f1x=float(R['obs'][k, n-50:n, b5+6].mean()))
rows = []
tests = [('lam0', (0,0,0)), ('lam0.5', (.5,.5,.5)), ('lam1', (1,1,1)), ('lam1.5', (1.5,1.5,1.5)),
         ('pitch only', (1,0,0)), ('roll only', (0,1,0)), ('height only', (0,0,1)), ('pitch+height', (1,0,1))]
for k in [0, 1, 2, 3, 4, 5, 8, 9, 11, 93]:
    H = HOLD[k]; r = dict(k=k, goal=str(np.round(R['goal'][k], 2)))
    for label, lam in tests:
        q, a, e, res = fixed_point3(W, H['tgt'], H['q'], H['a'], f1x=H['f1x'], lam=lam)
        r[label] = f'{np.linalg.norm(e):.3f}' + ('' if res < 1e-5 else '*')
        if label == 'lam1': r['body cmd at lam1'] = str(np.round(a[6:9], 2))
    rows.append(r)
print('Static hold error (m): body pose inputs moved from nominal toward the (clipped) commanded pose  (* = not converged)')
print(pd.DataFrame(rows).to_string())
```