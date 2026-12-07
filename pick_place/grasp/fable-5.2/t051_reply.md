HYPOTHESIS: The target gripper actuates roughly 3-4x slower than in training (finger command integrator step about 0.05-0.06 instead of 0.2); the policy's width regulator and close command are timed for the fast gripper, so at the arm reversal the fingers are still well above carton width in many episodes, the lifting hand tips the carton, and the release is late for the same reason.

The integrator-plus-lag model fits only to 1.2-1.9 mm, worse than I need, and the best-fitting speed shifts with the lag parameter (target 0.05 with lag 0.4, or 0.06 with lag 0.3). The recorded steady closing speed in the target is 40.8 mm/s, i.e. 2.04 mm/step, which corresponds to an integrator step of about 0.051 if the finger tracks the ramp exactly, so my remembered value 0.06 was slightly high. A first-order lag is evidently too crude for the finger actuator, so I will fit a second-order response (velocity state with damping and a position-error gain) plus the integrator step, by least squares on the recorded free finger motion in each environment. This is a model of the gripper data only, not of the policy. I want the residual below about 0.5 mm in the target before using it to predict finger openings under candidate edits.

```python
from scipy.optimize import minimize
def sim2(act7, w0, s, beta, gamma, v0=0.0):
    ca = 1 - w0/40.0; w = w0; v = v0; out = [w0]
    for a in act7:
        ca = float(np.clip(ca + s*np.sign(a), -1, 1))
        v = beta*v + gamma*(40*(1 - ca) - w)
        w = float(np.clip(w + v, 0, 80.0))
        out.append(w)
    return np.array(out)
def err2(params, d, Tf, wmax=79.8):
    s, beta, gamma = params; errs = []
    for e in range(d['obs'].shape[0]):
        o = d['obs'][e]; w = 1000*(o[:, 60] - o[:, 61]); T = Tf(e)
        if T < 10: continue
        ws = sim2(d['actions'][e, :T, 7], w[0], s, beta, gamma)
        errs.append(ws[:T+1] - w[:T+1])
    return float(np.sqrt(np.mean(np.concatenate(errs)**2)))
fits = {}
for name, d, Tf, x0 in [('target', tg, T_tg, [0.05, 0.3, 0.4]), ('train', tr, T_tr, [0.18, 0.3, 0.3])]:
    best = None
    for start in [x0, [x0[0], 0.0, 0.5], [x0[0]*1.1, 0.5, 0.2]]:
        r = minimize(err2, start, args=(d, Tf), method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-4, maxiter=400))
        if best is None or r.fun < best.fun: best = r
    fits[name] = best.x
    print(name, 'gripper model: s=%.4f beta=%.3f gamma=%.3f  RMS=%.2f mm' % (*best.x, best.fun))
# per-episode worst error in the target
P = fits['target']
worst = []
for e in range(20):
    o = tg['obs'][e]; w = 1000*(o[:, 60] - o[:, 61]); T = T_tg(e)
    ws = sim2(tg['actions'][e, :T, 7], w[0], *P)
    worst.append(round(float(np.abs(ws[:T+1] - w[:T+1]).max()), 1))
print('target: max abs error per episode (mm):', worst)
```