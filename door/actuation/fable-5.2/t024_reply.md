HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50, so unsaturated joint commands deliver 60% of their training force and the handle stalls near 1.09 rad for door rotations at one end of the range; the delay additionally leaves the feedback loops of the unloaded wrist joints 4 and 6 marginal, so force has to be restored on the load-carrying joints 0, 1, 2, 3 and 5 only.

The selective variant behaves as predicted. Scaling rows 0, 1, 2, 3 and 5 by 50/30 leaves the velocity-type root where it is in the recordings (0.97/0.96 against 0.94/0.96, while scaling all 7 rows gives 1.08/1.10), and adding a reduced velocity reading of 0.6 improves on the recordings (0.88/0.89, unstable in 0% and 7% of states against 12% and 28%) with the position-type root at 0.98/1.01 at the 90th percentile. On delivered force in the recorded target turn states, the selective scale raises joint 0 from 63% to 80% of training, joint 2 from 78% to 94%, joint 3 from 68% to 74% and joint 5 from 61% to 74%; at the stall states joints 0 and 5 go from 0.70 and 1.00 to 1.15 and 1.44, essentially what the training environment would deliver in that state (1.16 and 1.66). What I still lack is direct evidence that more force on those joints moves the stalled handle. The stall recordings contain small command fluctuations and a slow handle creep, so I will test whether the handle angle at the stall responds to the commands on joints 0, 1, 4, 5 and 6, which would give a measured sensitivity instead of an argument.

```python
# Stall states: does the handle angle respond to command fluctuations?  (target failures, t >= 280)
rows = []
for e in fail_tg:
    o = tg['obs'][e]; a = tg['actions'][e]
    seg = slice(280, 500)
    print(f'ep {e}: handle {o[280, 13]:.4f} -> {o[499, 13]:.4f}, hinge {o[280, 6]:.4f} -> {o[499, 6]:.4f}; std of handle over segment {o[seg, 13].std():.5f}; '
          f'command std a0 {a[seg, 0].std():.3f} a1 {a[seg, 1].std():.3f} a4 {a[seg, 4].std():.3f} a5 {a[seg, 5].std():.3f} a6 {a[seg, 6].std():.3f} a7 {a[seg, 7].std():.3f}')

# regression of the handle-angle change over a window on the mean delayed commands in that window (deviations from episode means)
def stall_regression(win=8, cols=(0, 1, 4, 5, 6)):
    X, Y, Yh = [], [], []
    for e in fail_tg:
        o = tg['obs'][e]; a = tg['actions'][e]
        am = a[280:500].mean(0)
        for t in range(284, 500 - win, 2):
            abar = a[t - 2:t - 2 + win].mean(0) - am          # commands that act during [t, t+win)
            X.append(abar[list(cols)]); Y.append(o[t + win, 13] - o[t, 13]); Yh.append(o[t + win, 6] - o[t, 6])
    X, Y, Yh = np.array(X), np.array(Y), np.array(Yh)
    Xc = np.c_[X, np.ones(len(X))]
    c, *_ = np.linalg.lstsq(Xc, Y, rcond=None); r2 = 1 - ((Xc @ c - Y) ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
    ch, *_ = np.linalg.lstsq(Xc, Yh, rcond=None); r2h = 1 - ((Xc @ ch - Yh) ** 2).sum() / ((Yh - Yh.mean()) ** 2).sum()
    return c, r2, ch, r2h, X.std(0), Y.std()
for win in (4, 8, 16):
    c, r2, ch, r2h, xs, ys = stall_regression(win)
    print(f'window {win:2d} steps: d(handle) per unit command over the window for a0,a1,a4,a5,a6: {c[:-1].round(4)} (R2 {r2:.2f}); d(hinge): {ch[:-1].round(4)} (R2 {r2h:.2f}); command std {xs.round(3)}, d(handle) std {ys:.5f}')

# same idea during the slow final part of the turn (handle 0.9-1.1, not yet stalled), all target episodes: handle rate vs commands
def turn_regression(eps, win=8, cols=(0, 1, 2, 3, 4, 5, 6), lo=0.85, hi=1.08):
    X, Y = [], []
    for e in eps:
        o = tg['obs'][e]; a = tg['actions'][e]
        for t in range(10, 500 - win, 2):
            if lo < o[t, 13] < hi and o[t, 6] < 0.1 and t < 280:
                X.append(a[t - 2:t - 2 + win].mean(0)[list(cols)]); Y.append((o[t + win, 13] - o[t, 13]) / win)
    X, Y = np.array(X), np.array(Y); Xc = np.c_[X, np.ones(len(X))]
    c, *_ = np.linalg.lstsq(Xc, Y, rcond=None); r2 = 1 - ((Xc @ c - Y) ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
    return c, r2, len(Y), X.mean(0), Y.mean()
c, r2, n, xm, ym = turn_regression(fail_tg + succ_tg)
print('late turn (handle 0.85-1.08), all target eps: handle rate per step vs mean commands a0..a6:', c[:-1].round(4), 'R2 %.2f n=%d mean rate %.4f' % (r2, n, ym))
```