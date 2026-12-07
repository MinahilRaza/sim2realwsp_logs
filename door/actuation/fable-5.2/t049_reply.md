HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the handle turn then advances at a third of the training speed while joint 1 runs at near free speed, so on rotated doors joint 1 reaches about 0.8 rad (where the policy stops pushing) before the handle reaches the 1.2 rad that releases the latch.

The constrained-motion model is only a rough fit. It captures that joints 0 and 2 move far less than a free arm would (joint 0 predicted 0.004, recorded 0.061, free 0.09; joint 2 predicted 0.018, recorded -0.039, free 0.10), but it overpredicts arc speed about threefold and correlates weakly with it in successes and training (0.18-0.20). The gripper's normal speed is also comparable to its tangent speed in my single straight-line frame, so the frame itself is too crude for an arc that turns through 0.8 rad. I will not rely on this model for numbers.

I will go empirical instead. The delayed loop makes the commands oscillate, which gives natural excitation. I will regress the recorded handle rate and joint 1 rate on the commands acting during each short window, across all target episodes, in the early and late parts of the turn, with a leave-one-episode-out check of predictive power. If the coefficients are stable and predictive, I will use them to estimate what the saved edit's commands do to handle progress per unit of joint 1 travel, with no assumption about loads. If they are unstable, I will fall back on the fixed-load estimate and say the gain is uncertain.

```python
def collect_reg(eps, lo, hi, win=8, delay=2, D=tg, tmax=300):
    X, Yh, Yq, E, TH = [], [], [], [], []
    for e in eps:
        o = D['obs'][e]; a = np.clip(D['actions'][e, :, :7], -1, 1)
        for t in range(10, 500 - win, 2):
            if lo < o[t, 13] < hi and o[t, 6] < 0.1 and t < tmax:
                X.append(a[t - delay:t - delay + win].mean(0))
                Yh.append((o[t + win, 13] - o[t, 13]) / (win * 0.05))
                Yq.append((o[t + win, 15] - o[t, 15]) / (win * 0.05))
                E.append(e); TH.append(o[t, 13])
    return np.array(X), np.array(Yh), np.array(Yq), np.array(E), np.array(TH)

def fit_reg(X, Y, TH, cols):
    Xc = np.c_[X[:, cols], TH, np.ones(len(X))]
    c, *_ = np.linalg.lstsq(Xc, Y, rcond=None)
    return c, Xc

all_tg = [i for i in range(20) if i not in (9,)]
cols = [0, 1, 2, 3, 4, 5, 6]
for (lo, hi) in [(0.3, 0.85), (0.85, 1.15)]:
    X, Yh, Yq, E, TH = collect_reg(all_tg, lo, hi)
    print(f"\n=== target, handle in ({lo},{hi}): n={len(X)}, mean handle rate {Yh.mean():.3f} rad/s, mean q1 rate {Yq.mean():.3f} rad/s")
    print("  command mean:", np.round(X.mean(0), 2), " std:", np.round(X.std(0), 2))
    for nm_, Y in (("handle rate", Yh), ("q1 rate", Yq)):
        c, Xc = fit_reg(X, Y, TH, cols)
        r2 = 1 - ((Xc @ c - Y) ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
        # leave-one-episode-out
        pred = np.zeros_like(Y); cs = []
        for e in np.unique(E):
            m_ = E != e
            ce, _ = fit_reg(X[m_], Y[m_], TH[m_], cols); cs.append(ce)
            pred[~m_] = np.c_[X[~m_][:, cols], TH[~m_], np.ones((~m_).sum())] @ ce
        r2cv = 1 - ((pred - Y) ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
        cs = np.array(cs)
        print(f"  {nm_:12s}: coef a0..a6 {np.round(c[:7], 3)}  handle-angle coef {c[7]:+.3f}  R2 {r2:.2f}  LOEO R2 {r2cv:.2f}")
        print(f"  {'':12s}  coef min over folds {np.round(cs[:, :7].min(0), 3)}")
        print(f"  {'':12s}  coef max over folds {np.round(cs[:, :7].max(0), 3)}")
```