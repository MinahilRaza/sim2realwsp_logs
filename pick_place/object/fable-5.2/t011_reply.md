HYPOTHESIS: The target carton is a scaled-down carton (body origin rests 1.9 cm lower, top about 3.8 cm lower, narrower); the policy times its closing by absolute hand height/proprioception learned for the tall carton, so the fingers close above or at the top of the short carton, the carton is pinched at its tip, tipped over or dragged, and success depends on a fragile reopen-descend-reclose recovery.

The failure table shows that all ten target failures go wrong at the grasp: fingers closing to near zero (0.002-0.005 in seeds 1, 35, 40), the carton being tipped over (seeds 4, 15, 24, 35, 37, 39, 40) or dragged and dropped (seeds 1, 5, 25); none fails in carry or release. Next I want the hand height and carton-relative offset at the moment the carton first moves (the effective contact), for target successes, target failures and training, to quantify how low the hand must be for a good grasp on the short carton and how that compares with the training contact height.

```python
def contact_stats(obs, act, e):
    o = obs[e]
    moved = np.where((np.linalg.norm(o[:, 7:10] - o[5, 7:10], axis=1) > 0.004) | (tilt(o[:, 10:14]) > 2))[0]
    if len(moved) == 0: return None
    t = moved[0]
    return t, o[t, 51], o[t, 51] - o[t, 9], o[t, 2], o[t, 0], o[t, 1], o[t, 60], o[t, 61], act[e, t - 1, 7]
print('TARGET: t_contact eefz eefz-milkz relz relx rely q0 q1 a_grip(prev)')
rows_s, rows_f = [], []
for e in range(20):
    r = contact_stats(obs_tg, act_tg, e)
    print(f'seed {seeds[e]:2d} succ {int(tg["success"][e])}', np.round(r, 3))
    (rows_s if tg['success'][e] else rows_f).append(r)
print('target success mean', np.mean(rows_s, 0).round(3)); print('target failure mean', np.mean(rows_f, 0).round(3))
rows = [contact_stats(obs_tr, act_tr, e) for e in range(100)]
ok = np.array([r for r, s in zip(rows, tr['success']) if s]); bad = np.array([r for r, s in zip(rows, tr['success']) if not s])
print('train success mean', ok.mean(0).round(3), 'std', ok.std(0).round(3))
print('train failure mean', bad.mean(0).round(3), 'std', bad.std(0).round(3))
print('train success eefz at contact percentiles 5/25/50/75/95', np.percentile(ok[:, 1], [5, 25, 50, 75, 95]).round(3))
print('train failure eefz at contact', bad[:, 1].round(3))
```