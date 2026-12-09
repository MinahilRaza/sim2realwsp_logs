HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the policy's static mapping from goal and arm state to joint targets has its own hold point 0.03-0.07 m from the goal when the body stays at its nominal pose.

The static fixed point reproduces the training hold state almost exactly: 0.073 against 0.075 m for goal 0, 0.038 against 0.039, 0.044 against 0.044 and 0.048 against 0.049 m for goals 1-3, with joint angles within 0.02 rad. So the standing offset is a property of the policy's static mapping, independent of dynamics and noise. The one mismatch, rollout 10, is a case where the hold gate latched at 0.015 m before the policy drifted back to its own hold point of 0.028 m. This gives me a dynamics-free tool to predict the hold error for any goal and any edit. Next I will use it to see what the hold point depends on: the error input scaled by 1.5, 2 and 3; the body pose and gravity inputs set to the pose the policy is commanding; and the body entries of the action history set to nominal. Whichever intervention moves the hold point toward the goal identifies the input pathway to edit.

```python
def body_from_actions(a9):
    ap, ar, ah = np.clip(a9[6:9], -1, 1)
    return ap*0.18, ar*0.20, 0.35 + 0.5*(ah + 1.0)*0.17

def static_obs2(q6, target_b, a9, f1x=0.0, err_scale=1.0, body_mode='nominal', acth_body=None):
    q7 = np.r_[q6, f1x]; tip, _ = fk(q7)
    frame = np.r_[q7 - DEFQ, np.zeros(7), target_b, 5.0*(np.asarray(target_b) - tip)*err_scale, np.zeros(3)]
    if body_mode == 'nominal':
        g = np.array([0, 0, -1.0]); bp = np.array([0, 0, 0.52])
    else:  # pretend the body is where the policy commands it
        p, r, h = body_from_actions(a9)
        g = np.array([np.sin(p), -np.sin(r)*np.cos(p), -np.cos(r)*np.cos(p)]); bp = np.array([p, r, h])
    ah = np.array(a9, float).copy()
    if acth_body is not None: ah[6:9] = acth_body
    return np.r_[np.zeros(6), g, bp, np.tile(frame, 6), np.tile(ah, 10)].astype(np.float32)

def fixed_point2(Wd, target_b, q0, a0, iters=500, alpha=0.15, **kw):
    q = np.array(q0, float); a = np.array(a0, float)
    for it in range(iters):
        a = np.clip(act_of(Wd, static_obs2(q, target_b, a, **kw)[None])[0], -3, 3)
        dq = np.clip(CENTER + np.clip(a[:6], -1, 1)*HALF, LO, HI) - q
        q = q + alpha*dq
    tip, _ = fk(np.r_[q, kw.get('f1x', 0.0)])
    return q, a, np.asarray(target_b) - tip, np.abs(dq).max()

rows = []
for k in [0, 1, 2, 3, 4, 5, 8, 9, 11, 93]:
    n = LR[k]
    q_rec = R['arm_q'][k, n-50:n].mean(0).astype(float); a_rec = R['actions'][k, n-50:n].mean(0).astype(float)
    tgt = R['obs'][k, n-50:n, b5+14:b5+17].mean(0).astype(float); f1x = float(R['obs'][k, n-50:n, b5+6].mean())
    r = dict(k=k, goal=str(np.round(R['goal'][k], 2)))
    for label, kw in [('orig', {}), ('err x1.5', dict(err_scale=1.5)), ('err x2', dict(err_scale=2.0)), ('err x3', dict(err_scale=3.0)),
                      ('body=cmd', dict(body_mode='cmd')), ('acth body nominal', dict(acth_body=(0, 0, 1.0))),
                      ('acth body 0', dict(acth_body=(0, 0, 0.0)))]:
        q, a, e, res = fixed_point2(W, tgt, q_rec, a_rec, f1x=f1x, **kw)
        r[label] = f'{np.linalg.norm(e):.3f}' + ('' if res < 1e-5 else f'(nc {res:.0e})')
    rows.append(r)
print('Static hold error |goal - tip| (m) at the fixed point, original weights, under input interventions')
print(pd.DataFrame(rows).to_string())
```