HYPOTHESIS: The target gripper actuates roughly 3-4x slower than in training (finger command integrator step about 0.05-0.06 instead of 0.2); the policy's width regulator and close command are timed for the fast gripper, so at the arm reversal the fingers are still well above carton width, the lifting hand tips the carton, and the release is late for the same reason.

The state is rebuilt and the event table matches the earlier one (training: close command a median 5 steps before the reversal; opening at reversal 48 mm against a grasp opening of 46 mm). Now I redo the gripper model fit with a plain-float simulation so it runs in seconds: command integrator step s, and a second-order finger response (velocity carry-over beta, position-error gain gamma), fitted on free finger motion before the reversal in each environment. This is a model of the gripper data only. I am looking for a residual below about 0.5 mm in the target and a clear separation of the integrator step between the two environments, which would also confirm the diagnosis quantitatively.

```python
from scipy.optimize import minimize
def sim2(signs, w0, s, beta, gamma):
    ca = 1.0 - w0/40.0; w = float(w0); v = 0.0; out = [w]
    for sg in signs:
        ca += s*sg
        if ca > 1.0: ca = 1.0
        elif ca < -1.0: ca = -1.0
        v = beta*v + gamma*(40.0*(1.0 - ca) - w)
        w += v
        if w > 80.0: w = 80.0; v = 0.0
        elif w < 0.0: w = 0.0; v = 0.0
        out.append(w)
    return out
def make_err(dd, ls):
    eps = []
    for e in range(dd['obs'].shape[0]):
        T = int(ls.t_rev.iloc[e]) - 1
        if T < 10: continue
        eps.append((np.sign(dd['act'][e, :T, 7]).tolist(), dd['width'][e, :T+1].copy()))
    def err(p):
        s, beta, gamma = p
        if s <= 0 or gamma <= 0 or beta < 0 or beta >= 1: return 1e3
        tot = 0.0; n = 0
        for sg, w in eps:
            ws = np.array(sim2(sg, w[0], s, beta, gamma)); tot += float(((ws - w)**2).sum()); n += len(w)
        return float(np.sqrt(tot/n))
    return err, eps
fits = {}
t0 = time.time()
for name, dd, ls, starts in [('target', D['tg'], ls_tg, [[0.05, 0.3, 0.4], [0.055, 0.0, 0.6]]), ('train', D['tr'], ls_tr, [[0.18, 0.3, 0.3], [0.2, 0.0, 0.5]])]:
    err, eps = make_err(dd, ls); best = None
    for st in starts:
        r = minimize(err, st, method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-4, maxiter=250))
        if best is None or r.fun < best.fun: best = r
    fits[name] = best.x
    worst = [round(float(np.abs(np.array(sim2(sg, w[0], *best.x)) - w).max()), 1) for sg, w in eps]
    print(name, 'gripper model: s=%.4f beta=%.3f gamma=%.3f  RMS=%.2f mm; max abs error per episode: median %.1f, worst %.1f' % (*best.x, best.fun, np.median(worst), max(worst)), ' (%.0f s)' % (time.time() - t0))
print('ratio of integrator steps train/target: %.2f' % (fits['train'][0]/fits['target'][0]))
```