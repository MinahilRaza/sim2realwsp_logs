HYPOTHESIS: unknown

The training labels match the description: most training episodes succeed, and those that fail usually never grasp or never lift. Next I'll print the target-rollout labels next to the matched training seeds, so I can see which phase the target failures stop at and whether the target successes are slower or faster than training.

```python
pn = list(tg['phase_names']); print(pn)
seeds = tg['seed']
rows=[]
for i,s in enumerate(seeds):
    rows.append([s, int(tr['success'][s]), int(tg['success'][i]), round(float(tr['episode_return'][s]),1), round(float(tg['episode_return'][i]),1)] + list(tr['phase_first_step'][s]) + ['|'] + list(tg['phase_first_step'][i]))
df = pd.DataFrame(rows, columns=['seed','trS','tgS','trR','tgR']+['tr_'+p for p in pn]+['|']+['tg_'+p for p in pn])
print(df.to_string())
print('train success rate', tr['success'].mean())
```