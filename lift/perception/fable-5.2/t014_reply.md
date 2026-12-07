HYPOTHESIS: The target environment's cube sensor reads the cube position with a constant +1.0 cm bias in world x plus 3 mm white noise per axis; the bias enters the first layer through the cube_pos-x and gripper_to_cube-x columns and shifts the grasp roughly 0.6–0.7 cm off-centre so that a fifth of grasps sit on the pad edge and slip, while the noise only adds sub-millimetre sideways wobble that is unrelated to the drops.

The bias is fixed in the world frame: across cube yaws from 4° to 352° the per-episode bias stays at 8.9–10.7 mm in x and within 0.9 mm in y, where a cube-fixed bias would have produced up to 10 mm in y. Wobble does not explain drops, since target episodes with a drop wobble less (0.73 mm) than those without (0.97 mm). The correction is tolerant of estimation error: being off by 1 mm leaves a residual of 0.006 against 0.059 uncorrected, and my estimate is good to about 0.1 mm. The 10 mm correction is now saved in b0, verified against the de-biased reference, and copied to /work/best_1. What remains is a prediction of the outcome and an internal check on real target data. I will fit how the grasp offset depends on cube x in each environment, which should show the same slope with an intercept shifted by the bias times the policy's tracking gain, and use the pooled drop rates per offset bin to predict success after the fix in both environments. I will also compare first-layer pre-activations between matched target and training episodes in the early steps, where the true states are nearly identical: the original weights should show a difference aligned with the bias direction, and the edited weights should remove it.

```python
ot, og = tr['obs'], tg['obs']
W = {n: load_original(n) for n in NAMES}; Wcur = current_weights()

# ---- grasp offset vs cube x0 in each environment (true offsets) ----
x0_t = ot[:, 5, 0]; x0_g = ot[:20, 5, 0]                       # true cube x at rest (target uses matched train value)
gt = st.gx_at_lift.values; gg = sg.gx_at_lift.values
def linfit(x, y):
    m = ~np.isnan(y); A = np.c_[x[m], np.ones(m.sum())]; c, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    r = y[m] - A @ c; return c, r.std(), m.sum()
ct, rt_, nt = linfit(x0_t, gt); cg, rg_, ng = linfit(x0_g, gg)
print('true grasp offset gx = slope*cube_x0 + intercept')
print('  train (n=%d): slope %.3f intercept %.4f m  resid sd %.4f' % (nt, ct[0], ct[1], rt_))
print('  target(n=%d): slope %.3f intercept %.4f m  resid sd %.4f' % (ng, cg[0], cg[1], rg_))
print('  -> policy follows cube x with gain %.2f; predicted grasp shift from a 10 mm bias = %.1f mm; observed intercept shift (at mean x0) = %.1f mm' % (
    1 - ct[0], -(1 - ct[0]) * 10, ((cg[0] * x0_g.mean() + cg[1]) - (ct[0] * x0_g.mean() + ct[1])) * 1e3))

# ---- pooled drop/failure rate per true-offset bin, and predicted success ----
P = pd.concat([st.assign(env='train'), sg.assign(env='target')]).dropna(subset=['gx_at_lift'])
bins = [-0.06, -0.025, -0.02, -0.015, -0.01, 0.0, 0.01, 0.04]
P['bin'] = pd.cut(P.gx_at_lift, bins)
tab = P.groupby('bin', observed=False).agg(n=('ep', 'size'), fail=('succ', lambda x: int((1 - x).sum())))
tab['p_fail'] = (tab.fail + 0.5) / (tab.n + 1.0)               # mildly smoothed
print('\npooled failure rate per true-offset bin (train+target):'); print(tab.round(3).to_string())
def predict(gx):
    gx = gx[~np.isnan(gx)]
    b = pd.cut(pd.Series(gx), bins)
    return 1 - tab.p_fail.reindex(b).values.mean()
never_t = st.gx_at_lift.isna().mean(); 
print('\npredicted success from the offset distribution alone:')
print('  target, original policy  (target offsets as recorded)      : %.3f   (actual 16/20 = 0.80)' % predict(gg))
print('  train , original policy  (train offsets as recorded)       : %.3f   (actual 91/100)' % predict(gt))
print('  target, edited policy    (= train offsets, bias cancelled)  : %.3f' % predict(gt))
shift_tr = (1 - ct[0]) * 0.010
print('  train , edited policy    (train offsets %+.1f mm)           : %.3f   (offsets up to %.1f mm, beyond the %.1f mm seen so far)' % (
    shift_tr * 1e3, predict(gt + shift_tr), (np.nanmax(gt) + shift_tr) * 1e3, np.nanmax(gt) * 1e3))
print('  share of grasps with true offset < -15 mm: target now %.2f -> after fix %.2f ; < -25 mm: %.2f -> %.2f' % (
    (gg < -0.015).mean(), (gt < -0.015).mean(), (gg < -0.025).mean(), (gt < -0.025).mean()))

# ---- internal check on real target data: first-layer pre-activations, matched episodes, early steps ----
T = slice(2, 40)
pre_tr = policy_forward(W, ot[:20, T].reshape(-1, 60))[1]
pre_tg_orig = policy_forward(W, og[:, T].reshape(-1, 60))[1]
pre_tg_edit = policy_forward(Wcur, og[:, T].reshape(-1, 60))[1]
d_orig = (pre_tg_orig - pre_tr).mean(0); d_edit = (pre_tg_edit - pre_tr).mean(0)
pred = 0.010 * bias_dir
print('\nfirst-layer pre-activation difference, target minus matched train, steps 2-39 (mean over 760 obs, per unit):')
print('  original weights: rms %.4f ; correlation with predicted bias direction %.3f ; regression slope on prediction %.3f' % (
    np.sqrt((d_orig ** 2).mean()), np.corrcoef(d_orig, pred)[0, 1], (d_orig @ pred) / (pred @ pred)))
print('  edited weights  : rms %.4f' % np.sqrt((d_edit ** 2).mean()))
h_tr = np.tanh(pre_tr).mean(0)
print('  hidden layer 0 mean activation gap to train: original %.4f -> edited %.4f (rms over units)' % (
    np.sqrt(((np.tanh(pre_tg_orig).mean(0) - h_tr) ** 2).mean()), np.sqrt(((np.tanh(pre_tg_edit).mean(0) - h_tr) ** 2).mean())))
a_tr = policy_act(W, ot[:20, T].reshape(-1, 60)).mean(0)
print('  mean action gap to train (8 actions): original %s' % (policy_act(W, og[:, T].reshape(-1, 60)).mean(0) - a_tr).round(3))
print('                                         edited   %s' % (policy_act(Wcur, og[:, T].reshape(-1, 60)).mean(0) - a_tr).round(3))
```