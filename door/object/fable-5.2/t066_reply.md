HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The funnel is essentially complete at the crossing: the finger position at crossing has a slope of only -0.014 against the initial along-lever offset, so starting 45 mm further out would move the crossing by about -0.6 mm (clearance -1.2 mm). The hook depth in the early turn, however, does depend on the initial offset (slope +0.128, r = 0.65), which taken at face value would cost another 5.7 mm of overlap under the edit. But the initial offset in the handle frame is produced by door placement and door yaw, so this correlation may be a kinematic effect of door yaw on where the hand settles, not a memory of the starting point; only the latter would carry over to the edit, because the edit changes the virtual arm start and not the door. I will separate the two by regressing hook depth jointly on door yaw and on the part of the initial offset that is not explained by yaw (the door translation). If the yaw term carries the effect and the residual-offset term is near zero, the edit's virtual start offset should not reduce hook depth.

```python
ep_s = S_.ep.astype(int).values
yaw_s = yaw_ep[ep_s]
door0 = obs_trn[ep_s, 0, 0:3].astype(np.float64); door_dx = (door0[:, 0] - door0[:, 0].mean()) * 1e3; door_dy = (door0[:, 1] - door0[:, 1].mean()) * 1e3
print("corr(x0, yaw) = %.2f | corr(x0, door_dx) = %.2f | corr(x0, door_dy) = %.2f | corr(yaw, door_dx) = %.2f, corr(yaw, door_dy) = %.2f" % (
    np.corrcoef(S_.x0, yaw_s)[0, 1], np.corrcoef(S_.x0, door_dx)[0, 1], np.corrcoef(S_.x0, door_dy)[0, 1], np.corrcoef(yaw_s, door_dx)[0, 1], np.corrcoef(yaw_s, door_dy)[0, 1]))
# x0 explained by yaw; residual = translation-driven part
slx, icx, *_ = stats.linregress(yaw_s, S_.x0); x0_res = S_.x0.values - (icx + slx * yaw_s)
print("x0 = %.1f + %.1f*yaw ; residual sd %.1f mm (range %.1f..%.1f)" % (icx, slx, x0_res.std(), x0_res.min(), x0_res.max()))
def ols(y, Xcols, names):
    X_ = np.column_stack([np.ones(len(y))] + Xcols); beta, res, rk, sv = np.linalg.lstsq(X_, y, rcond=None)
    resid = y - X_ @ beta; s2_ = resid @ resid / (len(y) - X_.shape[1]); cov = s2_ * np.linalg.inv(X_.T @ X_); se = np.sqrt(np.diag(cov))
    r2 = 1 - resid @ resid / ((y - y.mean()) ** 2).sum()
    return "  ".join(f"{n_}: {b_:+.3f} (se {s_:.3f})" for n_, b_, s_ in zip(['const'] + names, beta, se)) + f" | R2 {r2:.2f}"
for dep in ['hook_x', 'f1x', 'cross_clear', 'hand_x_cross']:
    y = S_[dep].values.astype(float)
    print(f"{dep:13s} ~ yaw[rad] + x0_resid[mm]:   ", ols(y, [yaw_s, x0_res], ['yaw', 'x0_resid']))
    print(f"{dep:13s} ~ yaw + door_dx + door_dy:    ", ols(y, [yaw_s, door_dx, door_dy], ['yaw', 'door_dx', 'door_dy']))
# time course of the dependence of along-lever hand position on the translation-driven start offset (memory of the start)
print("slope of hand along-lever position at time t on x0_resid (controlling for yaw):")
for t_ in [0, 10, 20, 30, 35, 40, 45, 50, 60, 70, 80, 100]:
    y = loc_tr[ep_s, t_, 0] * 1e3; X_ = np.column_stack([np.ones(len(y)), yaw_s, x0_res]); beta = np.linalg.lstsq(X_, y, rcond=None)[0]
    print(f"   t={t_:3d}: slope on x0_resid {beta[2]:+.3f} | slope on yaw {beta[1]:+7.1f} mm/rad | sd of position {y.std():.1f}")
```