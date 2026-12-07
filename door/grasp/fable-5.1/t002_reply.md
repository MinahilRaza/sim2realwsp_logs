HYPOTHESIS: unknown

The initial observations are identical in matched episodes, so the difference must be in dynamics (how the state responds to actions) or in how observations evolve. Target success is 85% (fails on episodes 1, 5, 14) versus 94% in training; the returns differ markedly even for successful episodes (e.g. ep 7: 377 vs 322, ep 9: 79 vs 99). I will now find the first time step where observations diverge in each matched pair, and which fields diverge first, to determine what physical quantity behaves differently (e.g. joint response to the same action targets, handle/latch behaviour, or door hinge).

```python
obs_tr = tr['obs'][:20]; obs_tg = tg['obs']
act_tr = tr['actions'][:20]; act_tg = tg['actions']
for e in range(20):
    d = np.abs(obs_tg[e]-obs_tr[e])
    # first step where any field differs by > 1e-6
    idx = np.argmax(d.max(1) > 1e-6)
    da = np.abs(act_tg[e]-act_tr[e])
    idxa = np.argmax(da.max(1) > 1e-6)
    fields_diff = [k for k,s in OBS_FIELDS.items() if d[idx,s].max()>1e-6]
    print(e, 'first obs diff step', idx, 'first act diff step', idxa, fields_diff[:6], np.round(d[idx].max(),6))
```