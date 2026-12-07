HYPOTHESIS: The target cube is larger and much heavier. In carry, the extra payload torque makes the arm sag (~3.5 mm). The bigger cube also stops the fingers earlier, so they read less closed than for a training cube, and the network holds lower (~2 mm when the reading is size-recalibrated). Target episodes also have more wide edge grasps, which the network holds lower still. ep2 fails separately from an approach collision.

The closure-recalibrated finger reading (R_clo, k = 1.231 from the mean cube sizes, fixed point at fully open) is much gentler than plain shifting or scaling: approach mean |Δa| is 0.003 vs 0.07–0.12. It adds a median 2.1 mm of carry rise in target, giving 5.7 mm [3.6–7.3] with E1, versus 5.0 [4.2–7.0] for E2 and 3.5 for E1 alone. Before choosing, I need to know where R_clo still changes behaviour:
1. Which approach states produce its p99 change of 0.087.
2. States where the fingers have closed on nothing (gap < 15 mm, cube on table). There the stretched reading goes beyond fully closed (x56 ≈ −4.1 vs −3.0 in data), and the regrasp decision depends on it.

I will also list the predicted final height of each target and training episode under E1, E2 and E1+R_clo, to see which gives the most margin on the weakest episodes (1, 3, 8, 9, 10, 15) without depending on a few of them. R_clo is acceptable if its larger changes sit only in rare transitional states and leave the reopen command (a7 sign) unchanged in closed-on-nothing states.

```python
W_cands = {'E1': Ws['E1'], 'E2': Ws['E2'], 'E1+Rclo': W_clo(k_clo, Ws['E1'])}
def ep_rises(Wd, O, h):
    out_ = np.full(O.shape[0], np.nan); A1 = act(Wd, O); A_0 = act(orig, O)
    for e in range(O.shape[0]):
        s_ = carry_sel(O, h, e)
        if len(s_) < 50: continue
        Oe = O[e, s_]; F = (A1[e, s_, :7] - A_0[e, s_, :7]).mean(0)
        Me = np.zeros((7,7))
        for j_ in range(7):
            dqv = np.zeros(7); dqv[j_] = hq
            Me[:, j_] = (np.asarray(policy_forward(Wd, move_obs(Oe, dqv))[5])[:,:7].mean(0) - np.asarray(policy_forward(Wd, move_obs(Oe, -dqv))[5])[:,:7].mean(0))/(2*hq)
        out_[e] = Jk[2] @ (-np.linalg.solve(Me, F))
    return out_
fz = {'train': O_tr[:,-1,2], 'target': O_tg[:,-1,2]}
RIS = {}
for nm_, Wd in W_cands.items():
    RIS[nm_] = {'train': ep_rises(Wd, O_tr, h1tr), 'target': ep_rises(Wd, O_tg, h1tg)}
print('target final z (orig) and predicted:')
for e in [1,3,8,9,10,15,0,11]:
    print(f'  ep{e:2d} {fz["target"][e]:.4f} ' + ' '.join(f'{nm_} {fz["target"][e]+RIS[nm_]["target"][e]:.4f}' for nm_ in W_cands))
for nm_ in W_cands:
    for env in ['train','target']:
        r_ = RIS[nm_][env]; ok = ~np.isnan(r_); z_ = fz[env][ok] + r_[ok]
        print(f'{nm_:8s} {env:6s} held eps {ok.sum():3d}: predicted final z <0.84: {(z_<0.84).sum()}, <0.845: {(z_<0.845).sum()}, min {z_.min():.4f}, 5th pct {np.percentile(z_,5):.4f}')
# where does R_clo change approach actions?
W_r = W_clo(k_clo)
for env, O, h in [('train', O_tr, h1tr), ('target', O_tg, h1tg)]:
    A1 = act(W_r, O); d_ = np.abs(A1 - A0[env])[:,:,:7].max(2)
    ap_ = (h[:,:,125] < -0.9); ap_[:, :20] = False
    gap_ = 1000*(O[:,:,56]-O[:,:,57])
    big = ap_ & (d_ > 0.03)
    print(env, 'approach states with max|da|>0.03:', big.sum(), 'of', ap_.sum(), '| their gap pct 10/50/90', np.percentile(gap_[big],[10,50,90]).round(1) if big.any() else '-', '| gap of all approach pct 10/50', np.percentile(gap_[ap_],[10,50]).round(1))
    cn = (gap_ < 15) & (h[:,:,125] > 0.9) & (O[:,:,2] < O[:,20:21,2] + 0.003)
    if cn.any():
        print('   closed-on-nothing states', cn.sum(), '| a7 sign agree', np.mean(np.sign(A1[cn][:,7]) == np.sign(A0[env][cn][:,7])).round(3), '| a7 mean', A0[env][cn][:,7].mean().round(3), '->', A1[cn][:,7].mean().round(3), '| max|da| arm med', np.median(d_[cn]).round(3))
```