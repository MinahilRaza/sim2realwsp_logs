HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the handle turn then advances at a third of the training speed while joint 1 runs at near free speed, so on rotated doors joint 1 reaches about 0.8 rad (where the policy stops pushing) before the handle reaches the 1.2 rad that releases the latch.

The windowed regression is not usable causally. Its coefficients are dominated by closed-loop feedback and between-episode differences: for example joint 2's command gets a negative coefficient early because the policy raises it when the handle lags, and joint 4 gets 0.52 late because failures happen to hold it more negative. So I still do not know whether more command on joint 0 actually speeds the handle. That matters because joint 0 and the back-driven joint 2 act on the same sideways direction, and two-thirds of the saved edit's command change is on joint 0.

A cleaner identification uses the plant dynamics directly. Each step, the handle's position increment follows the same one-step response as the joints, driven by the commands issued 2 and 1 steps earlier, so the one-step innovation of the handle increment regressed on those lagged commands estimates which joints' commands accelerate the handle. I will validate the method on joints 1 and 5, where the answer is known (mostly their own command), then apply it to the handle angle with handle-angle terms and per-episode intercepts, and check stability with leave-one-episode-out fits. If joint 0's coefficient is clearly positive, the saved edit's logic holds. If it is zero or negative, joint 0 should not be scaled and I must rethink which rows carry the benefit.

```python
def innov_reg(D, eps, PL, delay, target_col, lo=0.3, hi=1.1, tmax=300, extra_theta=True):
    """one-step innovation of a position increment regressed on lagged commands.
       dpos[t+1] = A dpos[t] + g . (b1 u[t-delay] + b2 u[t-delay+1]) - c(theta)"""
    A_, B_, C_, E_ = PL['A'], PL['B'], PL['C'], PL['E']
    b1, b2 = C_ * B_ - A_ * E_, E_
    X, Y, EP, TH = [], [], [], []
    for e in eps:
        o = D['obs'][e]; a = np.clip(D['actions'][e, :, :7], -1, 1); x = o[:, target_col]
        for t in range(delay + 2, 497):
            if lo < o[t, 13] < hi and o[t, 6] < 0.08 and t < tmax:
                X.append(b1 * a[t - delay] + b2 * a[t - delay + 1])
                Y.append((x[t + 2] - x[t + 1]) - A_ * (x[t + 1] - x[t]))
                EP.append(e); TH.append(o[t, 13])
    return np.array(X), np.array(Y), np.array(EP), np.array(TH)

def fit_innov(X, Y, EP, TH, mask=None):
    if mask is None: mask = np.ones(len(Y), bool)
    eps_u = np.unique(EP[mask])
    Dm = (EP[mask][:, None] == eps_u[None, :]).astype(float)
    Xc = np.c_[X[mask], TH[mask][:, None] * Dm.sum(1, keepdims=True), (TH[mask] ** 2)[:, None], Dm]
    c, *_ = np.linalg.lstsq(Xc, Y[mask], rcond=None)
    res = Y[mask] - Xc @ c
    r2 = 1 - (res ** 2).sum() / ((Y[mask] - Y[mask].mean()) ** 2).sum()
    return c[:7], r2

def report(D, eps, PL, delay, col, name, lo=0.3, hi=1.1):
    X, Y, EP, TH = innov_reg(D, eps, PL, delay, col, lo, hi)
    g_, r2 = fit_innov(X, Y, EP, TH)
    gs_ = np.array([fit_innov(X, Y, EP, TH, EP != e)[0] for e in np.unique(EP)])
    print(f"  {name:18s} n={len(Y):4d} R2 {r2:.2f}  g = {np.round(g_, 2)}")
    print(f"  {'':18s} LOEO min {np.round(gs_.min(0), 2)}  max {np.round(gs_.max(0), 2)}")
    return g_

print("TARGET, all 19 episodes with a turn, handle in (0.3, 1.1):")
for j in (1, 5, 0, 2, 3):
    report(tg, all_tg, PL_TG, 2, 14 + j, f"joint {j} position")
g_h_all = report(tg, all_tg, PL_TG, 2, 13, "HANDLE angle")
print("TARGET, early (0.3,0.85) and late (0.85,1.15):")
g_h_early = report(tg, all_tg, PL_TG, 2, 13, "HANDLE early", 0.3, 0.85)
g_h_late = report(tg, all_tg, PL_TG, 2, 13, "HANDLE late", 0.85, 1.15)
print("TARGET failures only / successes only:")
report(tg, fail_specific, PL_TG, 2, 13, "HANDLE failures")
report(tg, [i for i in range(20) if suc_t[i]], PL_TG, 2, 13, "HANDLE successes")
print("\nTRAINING, 100 episodes, handle in (0.3, 1.1):")
tr_eps = [i for i in range(100) if tr['success'][i]]
for j in (1, 0, 2):
    report(tr, tr_eps, PL_TR, 0, 14 + j, f"joint {j} position")
g_h_tr = report(tr, tr_eps, PL_TR, 0, 13, "HANDLE angle")
```