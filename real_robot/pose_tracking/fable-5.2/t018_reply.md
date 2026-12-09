HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the policy settles 0.03-0.07 m from the goal with the body frozen, for a reason not yet identified (not its own body commands in the action history).

The counterfactual refutes the idea that the arm holds back because of its own body commands in the action history. Setting those entries to the nominal body command moves the commanded fingertip by only 0.005-0.02 m, and the distance from goal to commanded fingertip does not shrink: it stays the same or grows in 13 of 15 cases (for example 0.049 to 0.054 and 0.037 to 0.050 m). So an edit that fixes the body outputs at nominal would not remove the offset. I still need to know where the offset comes from. Next I will build noise-free static observations (zero velocity, consistent history) and iterate the policy to its own fixed point for the four goals, to check that this static analysis reproduces the training offsets (0.075, 0.039, 0.044, 0.049 m). If it does, the offset is a static property of the policy's mapping, and I can measure how the hold point responds to the error input, the joint position input and the body pose inputs separately.

```python
def static_obs(q6, target_b, a9, f1x=0.0, body=(0.0, 0.0, 0.52), err_scale=1.0):
    q7 = np.r_[q6, f1x]
    tip, _ = fk(q7)
    frame = np.r_[q7 - DEFQ, np.zeros(7), target_b, 5.0*(np.asarray(target_b) - tip)*err_scale, np.zeros(3)]
    o = np.r_[np.zeros(6), [0, 0, -1.0], body, np.tile(frame, 6), np.tile(a9, 10)]
    return o.astype(np.float32)

def fixed_point(Wd, target_b, q0, a0, iters=400, alpha=0.2, **kw):
    q = np.array(q0, float); a = np.array(a0, float)
    for it in range(iters):
        a_new = act_of(Wd, static_obs(q, target_b, a, **kw)[None])[0]
        a = np.clip(a_new, -3, 3)
        qt = np.clip(CENTER + np.clip(a[:6], -1, 1)*HALF, LO, HI)
        dq = qt - q
        q = q + alpha*dq
    tip, _ = fk(np.r_[q, kw.get('f1x', 0.0)])
    return q, a, np.asarray(target_b) - tip, np.abs(dq).max()

# goal in base frame with body at nominal height: z_b = z - 0.52
def goal_b(g): return np.array([g[0], g[1], g[2] - 0.52])

print('Static fixed point of the ORIGINAL policy vs training hold state (last 50 steps)')
for k in [0, 1, 2, 3, 4, 5, 8, 9, 10, 11]:
    n = LR[k]
    q_rec = R['arm_q'][k, n-50:n].mean(0); a_rec = R['actions'][k, n-50:n].mean(0)
    tgt = R['obs'][k, n-50:n, b5+14:b5+17].mean(0).astype(float)
    f1x = float(R['obs'][k, n-50:n, b5+6].mean())
    tip_rec, _ = fk(np.r_[q_rec, f1x]); e_rec = tgt - tip_rec
    q, a, e, res = fixed_point(W, tgt, q_rec, a_rec, f1x=f1x)
    print(f'{k:3d} goal {np.round(R["goal"][k],2)} tgt_b {np.round(tgt,3)} | recorded |e| {np.linalg.norm(e_rec):.3f} e {np.round(e_rec,3)} | fixed point |e| {np.linalg.norm(e):.3f} e {np.round(e,3)} | max|q-q_rec| {np.abs(q-q_rec).max():.3f} resid {res:.1e}')
```