HYPOTHESIS: The target carton is a scaled-down carton (body origin rests 1.9 cm lower, top about 3.8 cm lower, narrower); the policy closes at a hand height learned for the tall carton, so on the short carton the fingers meet it at or near its top: target grasps succeed only when the hand happens to be at most about 4 cm above the carton origin at first contact (hand z ≤ 0.903 m) and fail when it is higher (≥ 0.906 m).

The contact statistics for the target separate perfectly: all ten successes have the hand 2.8-3.9 cm above the carton origin at first contact (hand z 0.894-0.903), all ten failures have it 4.4-5.8 cm above (hand z 0.906-0.922). My contact detector misfired for training (the carton settles 4 mm in the first steps), so I will redo it with a later reference and get the training contact heights: I expect training contacts at hand z about 0.93-0.94 (4.5-6 cm above the origin, which is fine for the tall carton whose top is 7.5 cm above its origin). That gives the required lowering of the hand, expressed both in absolute height and relative to the carton origin.

```python
def contact_stats(obs, act, e, ref=8):
    o = obs[e]
    cond = (np.linalg.norm(o[:, 7:10] - o[ref, 7:10], axis=1) > 0.004) | (tilt(o[:, 10:14]) > 2)
    cond[:ref] = False
    moved = np.where(cond)[0]
    if len(moved) == 0: return None
    t = moved[0]
    return t, o[t, 51], o[t, 51] - o[t, 9], o[t, 2], o[t, 0], o[t, 1], o[t, 60], o[t, 61], act[e, t - 1, 7]
rows = [contact_stats(obs_tr, act_tr, e) for e in range(100)]
ok = np.array([r for r, s in zip(rows, tr['success']) if s and r is not None]); bad = np.array([r for r, s in zip(rows, tr['success']) if (not s) and r is not None])
print('cols: t_contact eefz eefz-milkz relz relx rely q0 q1 a_grip(prev)')
print('train success mean', ok.mean(0).round(3), 'std', ok.std(0).round(3), 'n', len(ok))
print('train failure mean', bad.mean(0).round(3), 'std', bad.std(0).round(3), 'n', len(bad))
print('train success eefz-milkz at contact percentiles 5/25/50/75/95', np.percentile(ok[:, 2], [5, 25, 50, 75, 95]).round(3))
print('train success relz at contact percentiles 5/25/50/75/95', np.percentile(ok[:, 3], [5, 25, 50, 75, 95]).round(3))
print('train failure eefz-milkz at contact', np.sort(bad[:, 2]).round(3))
rs = np.array([contact_stats(obs_tg, act_tg, e) for e in range(20)])
sm = tg['success'] > 0
print('target success eefz-milkz', np.sort(rs[sm, 2]).round(3), 'relz', np.sort(rs[sm, 3]).round(3))
print('target failure eefz-milkz', np.sort(rs[~sm, 2]).round(3), 'relz', np.sort(rs[~sm, 3]).round(3))
# distance from carton top assuming top = origin + 0.075 (train, robosuite top_site, remembered) and scaled 0.7-0.765 for target
print('train success: top - eefz (top=origin+0.075):', np.percentile(0.075 - ok[:, 2], [5, 25, 50, 75, 95]).round(3))
print('target success: top - eefz (top=origin+0.055):', np.sort(0.055 - rs[sm, 2]).round(3))
print('target failure: top - eefz (top=origin+0.055):', np.sort(0.055 - rs[~sm, 2]).round(3))
# gripper tilt: direction of gripper z axis in world at contact
for nm, obs_, rws in [('train', obs_tr, rows), ('target', obs_tg, list(rs))]:
    zs = []
    for e, r in enumerate(rws):
        if r is None: continue
        t = int(r[0]); zs.append(Rot.from_quat(obs_[e, t, 52:56]).apply([0, 0, 1.0]))
    zs = np.array(zs); print(nm, 'gripper z-axis in world at contact: mean', zs.mean(0).round(3), 'std', zs.std(0).round(3))
```