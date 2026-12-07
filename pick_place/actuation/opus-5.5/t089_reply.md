HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed, and the policy, which reads its low joint_vel as "arriving", closes the gripper too early and above or off the carton, toppling it or pinching weakly.

The full probe table confirms the trade-off. The vel scale drives the target gain: good first closures on target d2 go 3 (orig) → 22 (×1.2) → 34 (×1.4) → 42 (×1.4+QP). It is also what suppresses closing on the train plant (none: 6 → 11 → 33 → 40). QP alone is nearly neutral, but it adds ~8–15 good closures on top of vel scaling across all target-like delays. gq1.5 is within probe noise and has no physical basis, since finger dynamics are only delayed, not slowed. off10 is a set-point shift that trades target d2 gains for many 'none' outcomes on d1, mid-stiffness and train, so I reject both. One untested physically consistent variant remains: the target joint_acc is also ~0.5–0.6× of train, so a complete correction of the derivative inputs would rescale joint_acc too. I'll also run a sensitivity check of vel scale (1.3/1.5) and predictor tau (0.05/0.15) to see how flat the result is around the physically derived values (1.4 from the 0.69–0.74 velocity ratio; tau = 2 steps of delay). A flat neighbourhood supports robustness; a sharp peak would mean best_1 is fragile.

```python
print(inspect.getsource(add_open_offset)[:600])
sens = OrderedDict()
base14 = make_edit({'joint_vel': 1.4})
sens['vel1.4+QP (best_1)'] = add_qpos_predictor(base14, 0.1)
sens['vel1.3+QP'] = add_qpos_predictor(make_edit({'joint_vel': 1.3}), 0.1)
sens['vel1.5+QP'] = add_qpos_predictor(make_edit({'joint_vel': 1.5}), 0.1)
sens['vel1.4+QP.05'] = add_qpos_predictor(base14, 0.05)
sens['vel1.4+QP.15'] = add_qpos_predictor(base14, 0.15)
sens['vel1.4 acc1.3+QP'] = add_qpos_predictor(make_edit({'joint_vel': 1.4, 'joint_acc': 1.3}), 0.1)
sens['vel1.4 acc1.7+QP'] = add_qpos_predictor(make_edit({'joint_vel': 1.4, 'joint_acc': 1.7}), 0.1)
# sanity: best_1 rebuilt equals saved edit
print('rebuild==saved:', all(np.allclose(sens['vel1.4+QP (best_1)'][k], load(k)) for k in ['W0', 'b0']))
G2 = {}
for cn, Wc in sens.items():
    for pn, pv in plants_y.items():
        c_, m_, _ = closure_summary(Wc, *pv); G2[(cn, pn)] = (c_['good'], c_['high'], c_['offset'], c_['none'])
for i_, nm in enumerate(['GOOD', 'HIGH', 'OFFSET', 'NONE']):
    print(nm); print(pd.Series({k: v[i_] for k, v in G2.items()}).unstack()[list(plants_y)].loc[list(sens)])
```