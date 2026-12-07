HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower); the policy closes its fingers on a timed, velocity-driven schedule with almost no dependence on hand height relative to the carton, so on the short carton it clamps the gable; a height-aware close gate addresses this, but the policy also uses its finger opening as a phase signal for the arm, which the gate must respect.

This check exposed a problem with the saved gate. In the recorded descent states after the first close (fingers partly closed, mean opening 0.030), forcing the fingers fully open changes the arm actions by 0.28-0.32 on average (joint 0 +0.55, joint 3 +0.30), which in the steady-response model means an extra hand motion of about +2 mm per step in x and y and 1.3 mm per step less descent; recorded descents are also slower with open fingers (-1.9 versus -2.8 mm per step). So partly closed fingers tell the arm "descend in place", and fully open fingers tell it "keep approaching"; a gate that holds the fingers fully open for 15-25 steps could push the hand off the carton. I need to separate what carries this signal — finger position or finger velocity — and whether holding the fingers at a partial opening (wider than the carton) keeps the arm in its descend-in-place mode.

```python
def arm_change(D, mod):
    o0 = raw_out(f32(orig), D); D2 = mod(D.copy()); o1 = raw_out(f32(orig), D2)
    da = clipa(o1[:, :7]) - clipa(o0[:, :7]); J = jac(D[:, 14:21])[:, :3]
    drift = np.einsum('nij,nj->ni', J, 0.008 * da) * 1000
    return np.abs(da).mean(), da.mean(0), drift.mean(0), (o1[:, 7] > 0).mean()
def set_q(qv, zero_vel=True):
    def f(D):
        D[:, 60] = qv; D[:, 61] = -qv
        if zero_vel: D[:, 62:64] = 0.0
        return D
    return f
def zero_vel(D): D[:, 62:64] = 0.0; return D
for nm, D in [('TARGET', Dtg), ('TRAIN', Dtr)]:
    print(nm, f'descent states (n={len(D)}), recorded q0 mean {D[:, 60].mean():.3f} std {D[:, 60].std():.3f}, |qvel0| mean {np.abs(D[:, 62]).mean():.3f}')
    for label, mod in [('qvel -> 0 only', zero_vel), ('q -> 0.040 (qvel kept)', set_q(0.040, False)), ('q -> 0.040, qvel 0', set_q(0.040)), ('q -> 0.036, qvel 0', set_q(0.036)), ('q -> 0.033, qvel 0', set_q(0.033)),
                       ('q -> 0.030, qvel 0', set_q(0.030)), ('q -> 0.027, qvel 0', set_q(0.027)), ('q -> 0.024, qvel 0', set_q(0.024))]:
        m, da, dr, cl = arm_change(D, mod)
        print(f'   {label:24s}: mean|d arm| {m:.3f} | d a0,a1,a3,a5 {da[[0, 1, 3, 5]].round(2)} | extra motion mm/step {dr.round(2)} | close frac {cl:.2f}')
```