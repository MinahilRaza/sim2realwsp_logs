HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower); the policy closes its fingers on a timed, velocity-driven schedule with almost no dependence on hand height relative to the carton, so on the short carton it clamps the gable; the repair must make the close decision respect the carton top.

The gate curves separate the candidates. Re-referencing the height readings (A) does not change the close fraction at any height (0.61-0.68 everywhere), confirming that the close decision does not use height, so no bias shift of readings can fix it. The relative-z gain (B, k = 6) gives only a soft gate (close fraction 0.14 at 9 cm, 0.41 at 6 cm, 0.64 at 4.5 cm), the same for both cartons, and it weakens the commanded descent above the carton (-4 instead of -11 mm per step). The constant bias (E) lowers closing equally at all heights. The size-aware gate (C) gives close fractions of 0.04-0.05 above 5 cm, 0.28 at 4.5 cm and the original 0.67-0.75 at 4 cm and below for the target carton, and for the training carton it closes above 7 cm and is original at 5.5 cm and below, with the descent unchanged. Next I will measure side effects on the recorded states by phase (approach, pre-contact after the first close, holding, lifted/carry, after placement) in both environments: gripper sign flips and arm action changes.

```python
def clipa(o): return np.clip(o, -1, 1)
def phase_masks(obs, act, ph, fc):
    E = obs.shape[0]; M = {k: np.zeros((E, 500), bool) for k in ['approach', 'precontact', 'hold_rest', 'lifted', 'after_place', 'other']}
    for e in range(E):
        r = contact_stats(obs, act, e); tc = int(r[0]) if r is not None else 500
        g = np.zeros(500, bool); g[1:] = ph[e, :-1, 1]
        placed = np.zeros(500, bool); placed[1:] = ph[e, :-1, 4]
        z0 = obs[e, 8, 9]
        for t in range(500):
            if placed[t]: M['after_place'][e, t] = True
            elif t < fc[e]: M['approach'][e, t] = True
            elif t < tc: M['precontact'][e, t] = True
            elif obs[e, t, 9] > z0 + 0.02 and (obs[e, t, 51] - obs[e, t, 9]) < 0.08: M['lifted'][e, t] = True
            elif g[t]: M['hold_rest'][e, t] = True
            else: M['other'][e, t] = True
    return M
Mtr = phase_masks(obs_tr, act_tr, ph_tr, fc_tr); Mtg = phase_masks(obs_tg, act_tg, ph_tg, fc_tg)
def side_effects(Wn, obs, M):
    o0 = raw_out(f32(cands['orig']), obs.reshape(-1, 64)).reshape(obs.shape[0], 500, 8)
    o1 = raw_out(f32(Wn), obs.reshape(-1, 64)).reshape(obs.shape[0], 500, 8)
    res = {}
    for k, m in M.items():
        if m.sum() == 0: continue
        s0 = o0[m][:, 7] > 0; s1 = o1[m][:, 7] > 0
        res[k] = (m.sum(), s0.mean(), s1.mean(), (s0 & ~s1).mean(), (~s0 & s1).mean(), np.abs(clipa(o1[m][:, :7]) - clipa(o0[m][:, :7])).mean())
    return res
for env, obs_, M in [('TRAIN', obs_tr, Mtr), ('TARGET', obs_tg, Mtg)]:
    print(env, ' per phase: n | close frac orig -> edit | close->open flips | open->close flips | mean |d arm action| (clipped)')
    for nm, Wn in cands.items():
        if nm == 'orig': continue
        res = side_effects(Wn, obs_, M)
        print('  ', nm)
        for k, v in res.items():
            print(f'      {k:12s} n {v[0]:6d} | {v[1]:.2f} -> {v[2]:.2f} | c->o {v[3]:.3f} | o->c {v[4]:.3f} | arm {v[5]:.3f}')
```