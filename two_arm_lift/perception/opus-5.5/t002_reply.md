HYPOTHESIS: unknown. Possibly a dynamics change (pot mass/friction, gripper or controller strength) that makes grasps slip or lifts fail; not yet tested.

The policy forward pass reproduces the recorded actions exactly (error 3e-8), so the observations are exactly the inputs used. Failures in the target are mixed. In several (seeds 5, 37, 43) grasp0 never happens. In others, grasp and lift happen but success is lost later (seeds 11, 30, 36 reach success or lift and then fail). So the problem is probably in grasping by robot0 and/or holding the pot up. Next I will compare these target episodes with the training episodes of the same seeds. Since the initial states are identical, the first steps should be identical too. The step where the observations first diverge, and the field where they diverge, should point at the physical difference.

```python
seeds_tg = tg['seed']
trl = lab[lab.file.str.contains('train')].set_index('seed')
print(trl.loc[seeds_tg][['label','episode_return','reach0','reach1','grasp0','grasp1','lift','success']].to_string())
# divergence: compare obs of target ep i vs train ep with same seed
fields = {str(k): OBS_FIELDS[k] for k in OBS_FIELDS}
print(list(fields.keys()))
for i, s in enumerate(seeds_tg[:6]):
    o_t = tg['obs'][i]; o_r = tr['obs'][s]
    d = np.abs(o_t - o_r)
    first = np.argmax(d.max(1) > 1e-6)
    print('seed', s, 'first diverge step', first, 'diff at step 0', d[0].max())
    # which field diverges first
    for t in range(first, first+3):
        top = sorted([(d[t][sl].max(), n) for n, sl in fields.items()], reverse=True)[:5]
        print('   t', t, [(n, round(float(v),5)) for v,n in top])
```