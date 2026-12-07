HYPOTHESIS: The target carton is ~3.7 cm shorter (centre rests at z 0.8624 vs 0.8809, same width), so the policy's descent, which is tuned to a fixed absolute grasp height, often closes the gripper above or at the top edge of the shorter carton and misses or topples it.

The "first a7>0" statistic is useless because the gripper command flickers positive at step ~6 in most episodes; I need the actual closing event (finger qpos dropping) and the hand height trajectory. I will print coarse time series (every 10 steps up to step 250) of eef z, milk z, the xy distance between hand and carton, gripper command and finger position for a few failing matched pairs (seeds 1, 4, 15, 35) and one success pair (seed 8), to see at what height the descent stops and when the fingers close in each environment. If the hypothesis is right, the target descent stops at roughly the training absolute height (grip site ≥ 4.5 cm above the lower carton centre, near its top edge) and the fingers close on nothing or on the very edge.

```python
def series(d, i, s, label):
    o = d['obs'][i]; a = d['actions'][i]
    T = np.arange(0, 260, 10)
    print(label, 'seed', s, 'succ', d['success'][i])
    print('  t      :', ' '.join(f'{t:6d}' for t in T))
    print('  eef z  :', ' '.join(f'{v:6.3f}' for v in o[T,51]))
    print('  milk z :', ' '.join(f'{v:6.3f}' for v in o[T,9]))
    print('  xy dist:', ' '.join(f'{v:6.3f}' for v in np.linalg.norm(o[T,49:51]-o[T,7:9],axis=1)))
    print('  a7     :', ' '.join(f'{v:6.2f}' for v in a[T,7]))
    print('  finger :', ' '.join(f'{v:6.3f}' for v in o[T,60]))
    print('  grasp  :', ' '.join(f'{int(v):6d}' for v in d['phases'][i][T,1]))
for s in [1, 4, 15, 35, 8]:
    i = list(seeds).index(s)
    series(tr, s, s, 'TRAIN ')
    series(tg, i, s, 'TARGET')
    print()
```