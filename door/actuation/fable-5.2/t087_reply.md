HYPOTHESIS: In the target environment the arm's joint actuation is weaker and delayed (the same command gives about 1/1.54 of the training joint motion, roughly two steps late), so the handle-turning push from joint 1 is backed off by the policy's posture schedule before the latch releases at about 1.2 rad, and the handle stalls at 1.0-1.16 rad.

The extended prediction says the submitted edit lifts the eight stall episodes from a mean final handle angle of 1.09 to 1.22 rad, converting 6 of 8 at a 1.2 rad release angle, and episode 11 behaves like the bulk (1.236). The margin is thin, though: four of the six converted cases land at 1.21-1.24. If the stall threshold were 0.1 higher only 2 of 8 would convert, and episodes 5 and 14 (the most rotated doors) stay short at about 1.15. The model assumes the push needed to keep the handle moving (about 0.45 of full joint-1 command) is constant up to the release angle, and that assumption carries the whole prediction. I can test it on data I have not used for calibration: the target successes pass through 1.0-1.2 rad before release with joint 1 pushing hard. If the handle rate there, at a given a1, is the same as the model's 0.2*(a1 - 0.45) rad/s, the threshold is constant and the prediction stands. If the rate collapses approaching 1.2 rad, the load rises near release and I need more margin than the model says. I will tabulate handle rate against handle angle and a1 before release, for target successes, target failures and training.

```python
import numpy as np, pandas as pd
tgd = np.load("/data/target_rollouts.npz"); trd = np.load("/data/train_rollouts.npz")
W_o = {n: load_original(n) for n in NAMES}

def rate_table(D, eps, label, lag=2, win=6):
    rows = []
    th_bins = [(0.6, 0.8), (0.8, 0.9), (0.9, 1.0), (1.0, 1.05), (1.05, 1.1), (1.1, 1.15), (1.15, 1.2), (1.2, 1.3)]
    for lo, hi in th_bins:
        acc = []
        for e in eps:
            o = D["obs"][e]; a = np.clip(D["actions"][e], -1, 1)
            th = np.abs(o[:, 13]); hin = o[:, 6]
            t = np.arange(lag, 500 - win)
            # pre-release states: hinge below 0.06, handle angle in bin
            m = (th[t] >= lo) & (th[t] < hi) & (hin[t] < 0.06)
            idx = t[m]
            if len(idx) == 0: continue
            rate = (th[idx + win] - th[idx]) / (win * 0.05)
            a_lag = np.stack([a[idx - lag + k] for k in range(win)], 0).mean(0)   # commands acting over the window (delay ~2)
            acc.append(np.c_[rate, a_lag[:, 1], a_lag[:, 0], a_lag[:, 2], a_lag[:, 3], a_lag[:, 5], o[idx, 15], hin[idx], np.full(len(idx), e)])
        if not acc: continue
        A_ = np.concatenate(acc, 0)
        # split by joint-1 command level
        for a_lo, a_hi in [(0.9, 1.01), (0.7, 0.9), (0.45, 0.7), (-1.0, 0.45)]:
            mm = (A_[:, 1] >= a_lo) & (A_[:, 1] < a_hi)
            if mm.sum() < 8: continue
            rows.append(dict(set=label, theta=f"{lo:.2f}-{hi:.2f}", a1=f"{a_lo:.2f}-{a_hi:.2f}", n=int(mm.sum()), n_eps=len(np.unique(A_[mm, 8])),
                             rate=round(A_[mm, 0].mean(), 3), model=round(0.2 * max(0.0, A_[mm, 1].mean() - 0.45), 3),
                             a1m=round(A_[mm, 1].mean(), 2), a0=round(A_[mm, 2].mean(), 2), a2=round(A_[mm, 3].mean(), 2),
                             a3=round(A_[mm, 4].mean(), 2), a5=round(A_[mm, 5].mean(), 2), q1=round(A_[mm, 6].mean(), 2), hinge=round(A_[mm, 7].mean(), 3)))
    return pd.DataFrame(rows)

succ = [e for e in range(20) if tgd["success"][e]]
stall = [2, 4, 5, 11, 12, 13, 14, 15]
pd.set_option("display.width", 250)
print(rate_table(tgd, succ, "target success").to_string(index=False))
print()
print(rate_table(tgd, stall, "target stall").to_string(index=False))
print()
tr_ok = [e for e in range(100) if trd["success"][e]]
print(rate_table(trd, tr_ok, "train success", lag=0).to_string(index=False))
```