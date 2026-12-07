HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the handle is driven by joint 1's push and stops (friction lock) once that command falls below about 0.45, which the policy's posture-based schedule does at q1 of 0.85-0.9, before the handle reaches the 1.2 rad that releases the latch.

The profile is the clearest evidence so far. In the failing episodes the handle rate follows joint 1's command almost linearly: 0.097 rad/s at a command of 0.94, 0.071 at 0.86, 0.039 at 0.68, 0.012 at 0.50 and 0.001 at 0.31, then zero. That is a slope of about 0.2 rad/s per unit of command with a stall threshold near 0.45. The handle is at 0.98 rad when the back-off starts and freezes at 1.09 rad, 0.11 rad short of release. So the handle still responds to the push when the policy withdraws it, and scaling row 1 has real leverage: the pre-clip command is still 0.68 at q1 0.80 and 0.50 at 0.85.

Before choosing gains I must settle joint 0. The late-window identification gave it a strongly negative effect on the handle (-0.82), which fits a physical story: pulling the latched door presses the latch on the frame and back-drives joint 2. If that is real, my saved edit's scaling of row 0 works against the turn exactly where it matters. I will re-estimate the late-phase response under several specifications (failures only, moving handle only, per-episode handle-angle slopes) and compare with the composite of per-joint responses and the tangent row. If joint 0's coefficient is negative in all of them, I will drop row 0 from the scaling. If it flips sign between specifications, I will treat it as unidentified and decide on other grounds.

```python
def innov_reg2(D, eps, PL, delay, target_col, lo, hi, tmax=320, min_rate=None):
    A_, B_, C_, E_ = PL['A'], PL['B'], PL['C'], PL['E']
    b1, b2 = C_ * B_ - A_ * E_, E_
    X, Y, EP, TH = [], [], [], []
    for e in eps:
        o = D['obs'][e]; a = np.clip(D['actions'][e, :, :7], -1, 1); x = o[:, target_col]
        for t in range(delay + 2, 495):
            if lo < o[t, 13] < hi and o[t, 6] < 0.08 and t < tmax:
                if min_rate is not None and (o[t + 4, 13] - o[t - 4, 13]) / 0.4 < min_rate: continue
                X.append(b1 * a[t - delay] + b2 * a[t - delay + 1])
                Y.append((x[t + 2] - x[t + 1]) - A_ * (x[t + 1] - x[t]))
                EP.append(e); TH.append(o[t, 13])
    return np.array(X), np.array(Y), np.array(EP), np.array(TH)

def fit2(X, Y, EP, TH, per_ep_slope=False, mask=None):
    if mask is None: mask = np.ones(len(Y), bool)
    eps_u = np.unique(EP[mask]); Dm = (EP[mask][:, None] == eps_u[None, :]).astype(float)
    th = TH[mask]
    cols_ = [X[mask], Dm, (th ** 2)[:, None]]
    cols_.append(Dm * th[:, None] if per_ep_slope else th[:, None])
    Xc = np.concatenate(cols_, 1)
    c, *_ = np.linalg.lstsq(Xc, Y[mask], rcond=None)
    res = Y[mask] - Xc @ c
    return c[:7], 1 - (res ** 2).sum() / ((Y[mask] - Y[mask].mean()) ** 2).sum()

def rep2(name, eps, lo, hi, col=13, per_ep_slope=False, min_rate=None, D=tg, PL=PL_TG, delay=2):
    X, Y, EP, TH = innov_reg2(D, eps, PL, delay, col, lo, hi, min_rate=min_rate)
    g_, r2 = fit2(X, Y, EP, TH, per_ep_slope)
    gs_ = np.array([fit2(X, Y, EP, TH, per_ep_slope, EP != e)[0] for e in np.unique(EP)])
    print(f"  {name:44s} n={len(Y):4d} R2 {r2:.2f} g={np.round(g_, 2)}  | a0 folds [{gs_[:,0].min():+.2f},{gs_[:,0].max():+.2f}] a1 [{gs_[:,1].min():+.2f},{gs_[:,1].max():+.2f}] a5 [{gs_[:,5].min():+.2f},{gs_[:,5].max():+.2f}]")
    return g_

succ_list = [i for i in range(20) if suc_t[i]]
print("HANDLE angle response to lagged commands, target, late phase:")
rep2("all, 0.85-1.15", all_tg, 0.85, 1.15)
rep2("all, 0.85-1.15, per-episode angle slope", all_tg, 0.85, 1.15, per_ep_slope=True)
rep2("all, 0.85-1.05", all_tg, 0.85, 1.05)
rep2("all, 0.95-1.15", all_tg, 0.95, 1.15)
rep2("failures, 0.85-1.15", fail_specific, 0.85, 1.15)
rep2("failures, 0.85-1.15, moving (>0.02 rad/s)", fail_specific, 0.85, 1.15, min_rate=0.02)
rep2("successes, 0.85-1.15", succ_list, 0.85, 1.15)
rep2("all, 0.85-1.15, moving (>0.02 rad/s)", all_tg, 0.85, 1.15, min_rate=0.02)
print("HANDLE, mid phase for comparison:")
rep2("all, 0.5-0.9", all_tg, 0.5, 0.9)
rep2("failures, 0.5-0.9", fail_specific, 0.5, 0.9)

print("\nper-joint position response rows, target, late phase (0.85-1.15), moving handle:")
Prow = np.zeros((7, 7))
for j in range(7):
    Prow[j] = rep2(f"joint {j}", all_tg, 0.85, 1.15, col=14 + j, min_rate=0.02)
r_late = np.array([0.061, 0.194, 0.235, 0.062, -0.064, -0.058, 0.0])
rho = np.mean([tangent_efficiency(W_orig, e)['radius'] for e in fail_specific])
print("handle radius (m per rad):", round(float(rho), 4))
print("composite handle response (tangent row x joint responses / radius):", np.round(r_late @ Prow / rho, 2))
```