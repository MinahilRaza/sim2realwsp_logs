HYPOTHESIS: unknown

The training labels look as described: most episodes reach, grasp and lift within about 40-90 steps, and a few fail late (e.g. seeds 11, 57, 68 succeed and then drop the pot). The target rows were cut from the output. Next I print only the target labels next to the matched training episodes (same seed), with phase first steps, returns and per-phase occupancy. I want to see whether target failures are failures to reach, to grasp, to lift, or to hold. A consistent pattern across failures (e.g. all grasp but never lift, or lift then drop) will point to a specific physical difference.

```python
names = list(tg['phase_names'])
seeds = tg['seed']
rows=[]
for i,s in enumerate(seeds):
    j = s  # training episode i has seed i
    assert tr['seed'][j]==s
    rows.append(dict(seed=s, tg_succ=tg['success'][i], tr_succ=tr['success'][j],
                     tg_ret=round(tg['episode_return'][i],1), tr_ret=round(tr['episode_return'][j],1),
                     **{f'tg_{n}':tg['phase_first_step'][i,k] for k,n in enumerate(names)},
                     **{f'tr_{n}':tr['phase_first_step'][j,k] for k,n in enumerate(names)}))
df = pd.DataFrame(rows); print(df.to_string())
# fraction of steps in each phase
print('target occupancy per episode:')
print(pd.DataFrame(tg['phases'].mean(1), columns=names, index=seeds).round(2).to_string())
print('train success rate', tr['success'].mean(), 'train mean return', tr['episode_return'].mean())
```