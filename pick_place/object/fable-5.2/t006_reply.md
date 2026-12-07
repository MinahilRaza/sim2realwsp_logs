HYPOTHESIS: The target carton is a scaled-down carton (about 12.4 cm tall instead of 16 cm, and narrower); the policy closes the gripper at roughly the same absolute hand height as in training (about 0.925-0.94 m), which on the shorter carton is at its very top (gable), so the fingers pinch only the tip (they close to 0.004 m instead of stopping at 0.024 m), the hold is weak or absent and the carton is dropped.

In target episode 1 the hand closes at step 96 at the same height as in training, the fingers close almost completely (0.004/-0.004), the carton is dragged along tilted without a real two-pad grasp, and it falls at about step 152; afterwards the policy retries repeatedly without success. In the matching training episode the fingers stop at 0.024 with a firm grasp. I now want to see what is different in target successes (how low the hand goes there and why), and collect statistics at the moment the gripper command switches to close: hand height, relative z in the gripper frame, carton height — for training, target successes and target failures. This will show which quantity determines the closing height and how many centimetres lower the hand must go.

```python
def first_close(act, start=20):
    # first step >= start where gripper action > 0 for 3 consecutive steps
    out = []
    for e in range(act.shape[0]):
        g = act[e, :, 7] > 0
        idx = -1
        for t in range(start, 497):
            if g[t] and g[t + 1] and g[t + 2]:
                idx = t; break
        out.append(idx)
    return np.array(out)
fc_tr = first_close(act_tr); fc_tg = first_close(act_tg)
def close_stats(obs, fc, mask, name):
    rows = []
    for e in np.where(mask)[0]:
        t = fc[e]
        if t < 0: continue
        o = obs[e, t]; o2 = obs[e, min(t + 8, 499)]
        rows.append([t, o[51], o[9], o[51] - o[9], o[2], o2[51], o2[51] - o2[9], o2[2], o2[60], o2[61], obs[e, t:t+40, 51].min()])
    rows = np.array(rows)
    print(name, 'n', len(rows))
    print('   cols: t_close, eef_z, milk_z, eef_z-milk_z, rel_z | +8 steps: eef_z, eef-milk z, rel_z, q0, q1 | min eef z next 40')
    print('   mean', rows.mean(0)); print('   std ', rows.std(0)); print('   min ', rows.min(0)); print('   max ', rows.max(0))
    return rows
r1 = close_stats(obs_tr, fc_tr, tr['success'] > 0, 'train success')
r2 = close_stats(obs_tr, fc_tr, tr['success'] == 0, 'train failure')
r3 = close_stats(obs_tg, fc_tg, tg['success'] > 0, 'target success')
r4 = close_stats(obs_tg, fc_tg, tg['success'] == 0, 'target failure')
print('target per-episode:'); 
for e in range(20):
    t = fc_tg[e]; o = obs_tg[e, t]; o2 = obs_tg[e, t + 8]
    s = seeds[e]; tt = fc_tr[s]; p = obs_tr[s, tt]; p2 = obs_tr[s, tt + 8]
    print(f'seed {s:2d} succ {int(tg["success"][e])} | target t {t:3d} eefz {o[51]:.3f} relz {o[2]:.3f} +8: eefz {o2[51]:.3f} relz {o2[2]:.3f} q {o2[60]:.3f} {o2[61]:.3f} tilt {tilt(o2[10:14]):5.1f} | train t {tt:3d} eefz {p[51]:.3f} relz {p[2]:.3f} +8: eefz {p2[51]:.3f} relz {p2[2]:.3f} q {p2[60]:.3f} {p2[61]:.3f} tilt {tilt(p2[10:14]):5.1f} succ {int(tr["success"][s])}')
```