HYPOTHESIS: the target door itself resists opening more (heavier/damped or spring-loaded hinge): the pull phase is slower, the hinge never fully reaches 0.4 and drifts back, and the handle slips out of the fingers, while the grasp/turn geometry is unchanged

During turning, the eef–handle offsets, finger opening and effective lever radius are identical in the two environments for successful episodes (dist ≈0.014, grip ≈0.032, radius ≈0.078), so the handle geometry is unchanged; the two target grasp failures (5, 14) look like the training failure mode (ep 11: dist 0.041, fingers fully closed) and may be chance. The systematic differences are in the pull phase: later opening, lower final hinge, drift-back, and fingers ending fully closed (handle lost). I will measure the pull phase: time from full handle turn to hinge>0.3, hinge angle gained per unit of eef displacement (slip indicator), hinge velocity, and the drift-back rate when the eef is still, to characterise the door's altered dynamics.

```python
def pull_stats(obs):
    rows=[]
    for e in range(obs.shape[0]):
        o=obs[e]; hq=o[:,13]; hinge=o[:,6]
        t_turn = np.argmax(hq>1.5) if (hq>1.5).any() else -1
        t_open = np.argmax(hinge>0.3) if (hinge>0.3).any() else -1
        # pull phase: from t_turn until hinge reaches 0.3 or end
        if t_turn<0: rows.append([np.nan]*7); continue
        t_end = t_open if t_open>0 else 499
        eef = o[t_turn:t_end+1,49:52]; ds = np.linalg.norm(eef[-1]-eef[0]); dth = hinge[t_end]-hinge[t_turn]
        # door max hinge and later drift
        t_max = np.argmax(hinge); drift = hinge[-1]-hinge.max()
        # grip at end
        rows.append([t_turn, t_open, t_end-t_turn, dth/max(ds,1e-6), hinge.max(), drift, o[-1,60]])
    return pd.DataFrame(rows, columns=['t_turn','t_open','pull_len','dtheta_per_m','max_hinge','drift','grip_end'])
p1=pull_stats(tr['obs'][:20]); p2=pull_stats(tg['obs'])
print(pd.concat([p1.add_suffix('_tr'),p2.add_suffix('_tg')],axis=1)[['t_turn_tr','t_turn_tg','pull_len_tr','pull_len_tg','dtheta_per_m_tr','dtheta_per_m_tg','max_hinge_tr','max_hinge_tg','drift_tr','drift_tg','grip_end_tr','grip_end_tg']].round(3).to_string())
pa=pull_stats(tr['obs']); print(pa.describe().round(3))
```