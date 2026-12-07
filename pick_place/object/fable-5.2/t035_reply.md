HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower); the policy closes its fingers on a timed, velocity-driven schedule with almost no dependence on hand height relative to the carton, so on the short carton it clamps the gable; the saved edit adds the missing dependence as a size-aware close gate.

The horizontal test shows restoring feedback along both horizontal directions (commanded motion along the displacement falls by about 3-7 mm per centimetre displaced), and in the recorded target descents between the first close and the contact the hand moved only 4-6 mm horizontally while descending 5 cm over 18 steps, ending at a relative offset of -24 ± 7 mm in x and 1 ± 5 mm in y. The commanded-motion zero is not a reliable absolute indicator (individual joints contribute large cancelling terms), so the better question is differential: how much do the arm actions change in exactly those recorded descent states if the fingers are fully open and still instead of chattering, and what extra hand drift per step does that imply through the joint response (about 0.008 rad per step per unit action, from the 0.16 rad/s seen at saturation).

```python
def descent_states(obs, act, fc):
    X = []; idx = []
    for e in range(obs.shape[0]):
        r = contact_stats(obs, act, e); tc = int(r[0]) if r is not None else 500
        for t in range(fc[e] + 2, tc - 1):
            X.append(obs[e, t]); idx.append((e, t))
    return np.array(X), idx
Dtg, idx_tg = descent_states(obs_tg, act_tg, fc_tg); Dtr, idx_tr = descent_states(obs_tr, act_tr, fc_tr)
for nm, D in [('TARGET', Dtg), ('TRAIN', Dtr)]:
    o0 = raw_out(f32(orig), D); Do = open_fingers(D); o1 = raw_out(f32(orig), Do)
    da = clipa(o1[:, :7]) - clipa(o0[:, :7])
    J = jac(D[:, 14:21])[:, :3]
    drift = np.einsum('nij,nj->ni', J, 0.008 * da) * 1000   # mm per step, using 0.16 rad/s per unit action
    base = np.einsum('nij,nj->ni', J, 0.008 * clipa(o0[:, :7])) * 1000
    actual = np.array([obs_[e, t + 1, 49:52] - obs_[e, t, 49:52] for (e, t), obs_ in zip(idx_tg if nm == 'TARGET' else idx_tr, [obs_tg if nm == 'TARGET' else obs_tr] * len(D))]) * 1000
    print(f'{nm} descent states n={len(D)}: q0 mean {D[:, 60].mean():.3f}; arm action change with fingers open: mean|d| {np.abs(da).mean():.3f}, signed per joint {da.mean(0).round(3)}')
    print(f'   steady-state model motion per step (mm): original {base.mean(0).round(2)}  vs recorded actual {actual.mean(0).round(2)}; extra due to open fingers {drift.mean(0).round(2)} (std {drift.std(0).round(2)})')
# also: how does the vertical descent rate depend on finger state in recorded data? compare recorded per-step dz for open (q0>0.037) vs partly closed fingers
for nm, D, idx, obs_ in [('TARGET', Dtg, idx_tg, obs_tg), ('TRAIN', Dtr, idx_tr, obs_tr)]:
    dz = np.array([obs_[e, t + 1, 51] - obs_[e, t, 51] for (e, t) in idx]) * 1000; q0 = D[:, 60]
    print(f'{nm}: recorded dz per step (mm): fingers open (q0>0.037) {dz[q0 > 0.037].mean():.2f} (n={np.sum(q0 > 0.037)}), partly closed {dz[q0 <= 0.037].mean():.2f} (n={np.sum(q0 <= 0.037)})')
```