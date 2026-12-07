HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50, so every unsaturated joint command delivers only 60% of its training force while the often-saturated joint 1 keeps about 88%; this imbalance makes the posture advance faster than the handle turns, the policy's posture-based schedule then backs off joint 1, and the handle stalls near 1.09 rad for door rotations at one end of the range.

The last run rejected one idea and sharpened another. The oscillation does not lower the average push: mean clipped commands in the target turn phase are equal to or higher than in training (a1 0.98 vs 0.67, a3 0.87 vs 0.86). The oscillation itself is carried entirely by the rate inputs (smoothing joint_vel, joint_acc and gripper_qvel together removes 60-90% of it), so it is a delay effect, but it is not what stalls the handle. What does differ is delivered force: multiplying mean commands by the stiffness (1.5 vs 2.5 in acceleration units per unit action) gives joint 0 at 65% of training, joint 2 at 67%, joint 3 at 60%, joint 5 at 54%, but joint 1 at 88%. Scaling the arm output rows by 50/30 would bring joints 0, 1, 2 and 5 to 90-95% and the elbow to about 70%. Before committing I want to know which joint motions actually turn the handle, so I will fit a kinematic relation between handle-angle change and joint displacements in the contact phase (a model of the data, pooled over both environments) and compare handle progress per unit joint motion between training, target successes and target failures.

```python
def collect_kin(D, eps, lag=5, lo=0.15, hi=1.05):
    X, Y, H = [], [], []
    for e in eps:
        o = D['obs'][e]; h = o[:, 13]
        for t in range(0, 500 - lag):
            if lo < h[t] < hi and lo < h[t + lag] < hi and o[t, 6] < 0.1:
                X.append(o[t + lag, 14:21] - o[t, 14:21]); Y.append(h[t + lag] - h[t]); H.append(o[t + lag, 6] - o[t, 6])
    return np.array(X), np.array(Y), np.array(H)

sets = {'train (100 eps)': (tr, [e for e in range(100) if tr['success'][e]]),
        'target success': (tg, succ_tg), 'target failure': (tg, fail_tg)}
fits = {}
for name, (D, eps) in sets.items():
    X, Y, H = collect_kin(D, eps)
    w, *_ = np.linalg.lstsq(X, Y, rcond=None)
    r2 = 1 - ((X @ w - Y) ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
    fits[name] = w
    print(f'{name:18s} n={len(Y):5d}  d(handle)/d(q_j) = {w.round(2)}  R2={r2:.3f}  mean dq per 5 steps {X.mean(0).round(4)}  mean d(handle) {Y.mean():.4f}')
# pooled fit and cross-prediction
Xp = np.concatenate([collect_kin(D, eps)[0] for D, eps in sets.values()]); Yp = np.concatenate([collect_kin(D, eps)[1] for D, eps in sets.values()])
wp, *_ = np.linalg.lstsq(Xp, Yp, rcond=None)
print('pooled weights', wp.round(2), ' R2 %.3f' % (1 - ((Xp @ wp - Yp) ** 2).sum() / ((Yp - Yp.mean()) ** 2).sum()))
for name, (D, eps) in sets.items():
    X, Y, H = collect_kin(D, eps)
    print(f'{name:18s} handle progress per step: actual {Y.mean()/5:.4f}, predicted by pooled kinematic weights {(X @ wp).mean()/5:.4f}; contribution per joint {(X.mean(0) * wp / 5).round(4)}')

# handle-angle progress vs joint-1 advance, binned by handle angle
print('\nd(handle)/d(q1) and d(handle)/d(q3) and d(handle)/d(q0) over 10-step windows, by handle bin')
for name, (D, eps) in sets.items():
    out = []
    for lo, hi in ((0.2, 0.5), (0.5, 0.8), (0.8, 1.0), (1.0, 1.1)):
        num = []; d1 = []; d3 = []; d0 = []
        for e in eps:
            o = D['obs'][e]; h = o[:, 13]
            for t in range(0, 490):
                if lo < h[t] < hi and o[t, 6] < 0.1:
                    num.append(h[t + 10] - h[t]); d1.append(o[t + 10, 15] - o[t, 15]); d3.append(o[t + 10, 17] - o[t, 17]); d0.append(o[t + 10, 14] - o[t, 14])
        out.append((np.sum(num) / np.sum(d1), np.sum(num) / np.sum(d3), np.sum(num) / np.sum(d0), np.mean(num) / 10))
    print(f'{name:18s}', ' | '.join('dq1 %.2f dq3 %.1f dq0 %.2f rate %.4f' % o for o in out))
```