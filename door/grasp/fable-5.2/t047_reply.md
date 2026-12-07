HYPOTHESIS: The target gripper is weak (finger speed capped near 0.05 m/s versus 0.157 in training), so finger 0 cannot open while its tip overlaps the handle in depth; the policy reads opening almost only from finger 1, believes the gripper is open and keeps pushing, and later under-commands the pull.

The depth sweep shows the policy's advance is essentially a servo on the finger reading with little depth dependence over 15-65 mm: fully open gives about -34 mm/step (advance), a symmetric 15 mm opening gives roughly 0 to -7, and both closed gives +15 to +25 (retreat). The edited policy with the stuck pattern reproduces the closed-gripper response (+20 to +27) and fades as the lag shrinks (+9 to +19 at half lag, about 0 to +11 at 7 mm lag), while it is identical to the original when the fingers are fully open. So the retreat is not depth-limited, but it is lag-limited: it decays as finger 0 opens. Whether the excursion is modest depends on how much of a commanded step the arm actually executes, so I will now fit a simple first-order model of realised joint motion versus command from the recorded data, and recompute the commanded motion in the actual stuck states per episode. If realised motion is a small fraction of the command (I expect under 20% with kp 50 and critical damping, a remembered-formula estimate to be checked against the fit), the retreat over the roughly 14 steps the finger needs is a few centimetres at most.

```python
# 1) tracking model: dq[t+1] = alpha*dq[t] + beta*0.05*a[t], fit on free-motion steps (t<40) in both envs
def fit_track(O, A, t0=2, t1=40):
    q = O[:, :, 14:21]
    dq_prev = q[:, t0:t1] - q[:, t0 - 1:t1 - 1]
    dq_next = q[:, t0 + 1:t1 + 1] - q[:, t0:t1]
    cmd_ = 0.05 * np.clip(A[:, t0:t1, :7], -1, 1)
    res = []
    for j in range(7):
        X = np.stack([dq_prev[..., j].ravel(), cmd_[..., j].ravel()], 1)
        y = dq_next[..., j].ravel()
        co = np.linalg.lstsq(X, y, rcond=None)[0]
        r2 = 1 - ((y - X @ co) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        res.append((co[0], co[1], r2))
    return np.array(res)
ft_tr = fit_track(Otr, Atr); ft_tg = fit_track(Otg, Atg)
print('tracking fit per joint [alpha, beta, r2]  (steady-state fraction = beta/(1-alpha))')
print('train :', np.round(ft_tr, 3).tolist())
print('target:', np.round(ft_tg, 3).tolist())
print('steady-state fraction train', np.round(ft_tr[:, 1] / (1 - ft_tr[:, 0]), 3), 'target', np.round(ft_tg[:, 1] / (1 - ft_tg[:, 0]), 3))
# 2) actual stuck states per target episode: commanded local displacement orig vs edit
print('\nactual target states with detector>0.5: commanded handle-in-gripper displacement mm/step [x(+retreat) y z], orig -> edit')
for e in range(20):
    m = det_tg[e] > 0.5
    if m.sum() >= 2:
        S = Otg[e][m]
        lo_ = local_disp(a_out(WORIG_, S)); le_ = local_disp(a_out(WFULL_, S))
        print('ep%2d n=%3d orig %s -> edit %s | edit x: min %+.1f q25 %+.1f max %+.1f | frac edit x>0: %.2f' % (e, m.sum(), lo_.mean(0).round(1), le_.mean(0).round(1), le_[:, 0].min(), np.quantile(le_[:, 0], .25), le_[:, 0].max(), (le_[:, 0] > 0).mean()))
print('\ntrain states with detector>0.5:')
for e in range(100):
    m = det_tr[e] > 0.5
    if m.sum() >= 2:
        S = Otr[e][m]
        lo_ = local_disp(a_out(WORIG_, S)); le_ = local_disp(a_out(WFULL_, S))
        print('ep%2d %s n=%3d orig %s -> edit %s | frac edit x>0: %.2f' % (e, 'S' if succ_tr[e] else 'F', m.sum(), lo_.mean(0).round(1), le_.mean(0).round(1), (le_[:, 0] > 0).mean()))
```