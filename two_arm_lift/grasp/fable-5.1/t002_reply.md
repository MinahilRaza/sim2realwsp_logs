HYPOTHESIS: unknown

The target failures are mixed: some never grasp (seeds 14, 65), some grasp and lift and reach success but then lose it (seeds 56, 68, 73, 79 reached success at step ~75-85 but failed at step 500), which suggests the pot is dropped or slips after being lifted — pointing to a physical change (e.g. heavier pot, lower friction, different handle) rather than a perception change. Next I compare the matched training episodes (same seeds) for phase timings, and find the first step at which the observations diverge between the matched pairs, per observation field, to see which channel reveals the environment difference first.

```python
seeds_tg = tg['seed']
print('target seeds', seeds_tg)
pf_tr = tr['phase_first_step']; pf_tg = tg['phase_first_step']
print('seed | train phases (r0 r1 g0 g1 lift succ) succ | target phases succ')
for i, s in enumerate(seeds_tg):
    print(s, pf_tr[s], tr['success'][s], round(float(tr['episode_return'][s]),1), '|', pf_tg[i], tg['success'][i], round(float(tg['episode_return'][i]),1))

# first divergence between matched episodes
fields = list(OBS_FIELDS.keys())
print(fields)
for i, s in enumerate(seeds_tg[:6]):
    d = np.abs(tr['obs'][s] - tg['obs'][i])  # [500,119]
    da = np.abs(tr['actions'][s] - tg['actions'][i])
    # first step where any obs differs by > 1e-6
    steps = np.where(d.max(1) > 1e-6)[0]
    asteps = np.where(da.max(1) > 1e-6)[0]
    print('seed', s, 'first obs diff step', steps[:3], 'first action diff step', asteps[:3])
    t0 = steps[0]
    for f in fields:
        sl = OBS_FIELDS[f]
        if d[t0, sl].max() > 1e-6:
            print('   ', f, d[t0, sl].round(5), 'train', tr['obs'][s][t0, sl].round(4), 'target', tg['obs'][i][t0, sl].round(4))
```