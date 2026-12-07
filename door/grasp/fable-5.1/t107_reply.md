HYPOTHESIS: the slower target gripper (finger speed capped at 0.05 m/s) removes the thin margin between finger opening and the eef reaching the lever; because the arm pathway treats finger opening as a "go" signal (open fingers → eef advances ~1.6 mm/step faster toward the handle), the jam can be prevented either by a decisive open command (gripper readout) or by making the arm's go-signal more conservative (perceive fingers as less open than they are), so the lever is met only by fully open fingers.

The Jacobian model (R² ≥ 0.96) shows the arm pathway's reaction to more-open fingers is an extra ~1.6 mm/step of eef motion toward the handle on top of a 2.2 mm/step baseline — the arm follows the fingers, which explains why in both environments the fingers are only ~0.02 open on arrival and why a few mm of finger lag (the target cap) decides whether the fingertip clears the lever. Faster finger opening alone would thus be partly cancelled by a faster arm, so I now evaluate the complementary perception edit: scale the finger-position/velocity input columns of W0 (with b0 compensation so "closed" is unchanged) so the network perceives the fingers as, e.g., 70% as open as they really are; the arm then advances only once the real fingers are wider open. Before committing I measure how strongly this changes actions in each phase (approach, window, turning, pulling), since the same perception feeds the gripper servo and the turning behaviour.

```python
mu, var, eps = NORM['obs_mean'], NORM['obs_var'], NORM['epsilon']
print('norm gripper_qpos mean/std', mu[60:64].round(4), np.sqrt(var[60:64] + eps).round(4))
def perceive_scaled(X_, s, g_closed=(0.001, -0.001)):
    Xc = X_.copy()
    Xc[:, 60] = g_closed[0] + s * (X_[:, 60] - g_closed[0]); Xc[:, 61] = g_closed[1] + s * (X_[:, 61] - g_closed[1])
    Xc[:, 62:64] = s * X_[:, 62:64]
    return Xc
X_ = otr.reshape(-1, 64); ph = window_masks(X_, 500)
a_o = policy_act(W, X_)
for s in [0.8, 0.7, 0.6]:
    a_c = policy_act(W, perceive_scaled(X_, s))
    print(f's={s}: ' + ' | '.join(f"{p}: arm|da| {np.abs(a_c[m, :7] - a_o[m, :7]).mean():.3f} (std {a_o[m, :7].std():.2f}) da7 {(a_c[m, 7] - a_o[m, 7]).mean():+.2f} open {(a_o[m, 7] < 0).mean():.2f}->{(a_c[m, 7] < 0).mean():.2f}" for p, m in ph.items()))
# how does the arm's "go" shift: in open window, eef motion along handle direction under perception scaling
m2 = ph['open'] & (X_[:, 60] < 0.035)
for s in [0.7]:
    a_c = policy_act(W, perceive_scaled(X_[m2], s)); a_oo = a_o[m2]
    dcmd = (a_c[:, :7] - a_oo[:, :7]).mean(0) * 0.05 * 0.13
    print('s=0.7 open window: extra eef motion along handle dir per step', ((dcmd @ J) @ unit_to_handle).round(5), ' (baseline +0.0022)')
```