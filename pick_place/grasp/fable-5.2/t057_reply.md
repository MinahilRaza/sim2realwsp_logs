HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper (late for far cartons, throttled by the width regulator for the others), so at the arm reversal the fingers are still well above carton width, the lifting hand tips the carton, and the release is late for the same reason.

The closed-loop replay on training arm states reproduces the recorded target opening at the reversal with a mean absolute error of 3.9 mm (correlation 0.77); it is on average about 3 mm too wide and up to 10 mm off in episodes where a7 dithers around zero. That is good enough to compare edits whose effects are 10-25 mm, but not to predict individual outcomes. The recorded target data also show that the opening gap at reversal does not separate held from tipped cartons cleanly (held with gaps of 12-21 mm, tipped with 14-16 mm), so the safest design goal is to reproduce the training coordination: fingers at grasp width when the arm reverses, and not much earlier. To set the tolerance on "not much earlier", I will use the training data: how many steps before the reversal the fingers arrive at grasp width in each training episode, and whether early arrival is associated with failure. If early arrival is harmless in training, the edit can err on the early side; if it is harmful, timing must be tighter.

```python
rows = []
dd = D['tr']
for _, r in ls_tr.iterrows():
    e = int(r.ep)
    if r.t_rev < 50 or np.isnan(r.grasp_w): continue
    w = dd['width'][e]; tr_ = int(r.t_rev)
    # first step from which the opening stays within 3 mm of the grasp opening until 4 steps after the reversal
    k_arr = -4
    for k in range(-4, 40):
        if (w[tr_-k:tr_+5] <= r.grasp_w + 3).all(): k_arr = k
        else: break
    o = dd['obs'][e]
    zbot = o[tr_-2:tr_+3, 51].min()
    rows.append(dict(seed=int(r.seed), succ=r.succ, held=r.held, k_arr=k_arr, dz_arr=1000*(o[tr_-max(k_arr, 0), 51] - zbot), grasp_w=r.grasp_w,
                     w_k15=w[tr_-15], w_k10=w[tr_-10], w_k5=w[tr_-5], w_k0=w[tr_], mx=r.mx))
A = pd.DataFrame(rows)
A['bin'] = pd.cut(A.k_arr, [-10, -3, -1, 1, 3, 6, 40])
print('TRAIN: finger arrival at grasp opening, in steps before the arm reversal (negative = after), vs outcome')
print(A.groupby('bin', observed=True).agg(n=('succ', 'size'), success=('succ', 'mean'), held=('held', 'mean'), dz_arr=('dz_arr', 'median'), grasp_w=('grasp_w', 'median')).round(2).to_string())
print('\nopening minus grasp opening at k=15,10,5,0 (train, percentiles 10/50/90):')
for c in ['w_k15', 'w_k10', 'w_k5', 'w_k0']:
    print(c, (A[c] - A.grasp_w).quantile([.1, .5, .9]).round(1).tolist(), ' absolute opening:', A[c].quantile([.1, .5, .9]).round(1).tolist())
print('\nearly arrivals (k_arr >= 6):'); print(A[A.k_arr >= 6].round(1).to_string())
print('\ntraining failures:'); print(A[~A.succ].round(1).to_string())
print('episodes without grasp in training:', ls_tr[ls_tr.grasp_w.isna()][['seed', 'succ', 'mx', 't_rev', 'w_rev']].round(2).to_dict('records'))
```