HYPOTHESIS: The target gripper actuates ~3.3x slower (finger command integrator step 0.06 instead of 0.2); the policy's approach has a finger-width regulator whose set point falls faster than the slow fingers can follow, so at the arm reversal the opening is still well above carton width in many episodes, the lifting hand tips the carton, and the release is late for the same reason.

The sweep shows a real regulator: a7 falls by about 0.05 per mm of closing, and the opening at which a7 changes sign drops from 80 mm (16 or more steps before reversal) to 74, 68, 62, 54 and 32 mm at 12, 10, 8, 6 and 4 steps in the median episode, i.e. up to 10 mm/step at the end, while the target fingers manage 2.4 mm/step. The spread between episodes is large (at 8 steps before reversal the set point ranges from 32 to 80 mm), so a single constant offset would close far too early in some episodes and too late in others. To design and test edits properly I need a predictor of the finger opening at the reversal for any gripper readout. I will fit a small model of the gripper (command integrator plus first-order lag) to the recorded finger motion, then replay it along the recorded training arm states with the slow speed and check it against the 20 real target episodes. If the predicted openings at reversal match the recorded target ones within a few millimetres, I have an offline test for candidate edits on all 100 initial states.

```python
# 1) gripper model: ca += s*sign(a7) clipped to [-1,1]; target opening = 40*(1-ca) mm; opening follows with a first-order lag alpha
def sim_free(act7, w0, s, alpha, ca0):
    ca = ca0; w = w0; out = [w0]
    for a in act7:
        ca = float(np.clip(ca + s*np.sign(a), -1, 1))
        w = w + alpha*(40*(1 - ca) - w)
        out.append(w)
    return np.array(out)
def fit_err(d, s, alpha, tmax_fn):
    errs = []
    for e in range(d['obs'].shape[0]):
        o = d['obs'][e]; w = 1000*(o[:, 60] - o[:, 61]); T = tmax_fn(e)
        if T < 10: continue
        ca0 = 1 - w[0]/40.0
        ws = sim_free(d['actions'][e, :T, 7], w[0], s, alpha, ca0)
        errs.append(ws[:T+1] - w[:T+1])
    return np.sqrt(np.mean(np.concatenate(errs)**2))
T_tr = lambda e: int(ls_tr.t_rev.iloc[e]) - 1 if ls_tr.t_rev.iloc[e] > 0 else 0     # free finger motion only (before reversal / contact)
T_tg = lambda e: int(ls_tg.t_rev.iloc[e]) - 1 if ls_tg.t_rev.iloc[e] > 0 else 0
for name, d, Tf, sgrid in [('train', tr, T_tr, [0.18, 0.2, 0.22]), ('target', tg, T_tg, [0.05, 0.06, 0.07])]:
    for s in sgrid:
        print(name, 's=%.2f' % s, {a: round(fit_err(d, s, a, Tf), 2) for a in [0.3, 0.4, 0.5, 0.6, 0.8, 1.0]})
```