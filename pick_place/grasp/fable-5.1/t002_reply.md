HYPOTHESIS: unknown

Target failures mostly never grasp (reach happens, but grasp "no"), and the successes are delayed by ~30-50 steps compared to the typical training timings (grasp median 74 in training vs ~100 here). This suggests the hand reaches the carton region but something about the gripper/contact or object differs. Now I compare the matched training episodes (same seed) to see the training phase timings for the same initial states, and compute per-field observation differences between target and training at matched early steps (before actions diverge) to identify what changed in the environment.

```python
seeds = tg['seed']
trs = tr['seed']
print(lab[lab.file.str.contains('train') & lab.seed.isin(seeds)].to_string())
# matched episodes: training ep idx with same seed
idx_tr = [int(np.where(trs==s)[0][0]) for s in seeds]
# compare observations at step 0
o_tr0 = tr['obs'][idx_tr, 0]; o_tg0 = tg['obs'][:, 0]
d0 = o_tg0 - o_tr0
print('step0 max abs diff per field:')
for name, sl in OBS_FIELDS.items():
    print(f'{name:22s}', np.abs(d0[:, sl]).max(axis=0))
```