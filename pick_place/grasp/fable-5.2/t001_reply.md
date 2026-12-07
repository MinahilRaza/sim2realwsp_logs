HYPOTHESIS: unknown

Nothing has been run yet, so I have no evidence about what differs in the target environment. I will start by loading both rollout files and the labels, then compare matched episodes (same seed) on outcome, return and the first step at which each phase is reached. This should show which phase breaks in the target environment (reach, grasp, lift, carry, place or back_off) and whether failures are early or late. A clear phase where target episodes stall while their training twins proceed would give a first hypothesis; if phases look the same, I will look at the observations and action tracking next.

```python
import numpy as np, pandas as pd

tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)

print('train keys:', list(tr.keys()))
for k in tr.keys():
    print(' ', k, tr[k].shape, tr[k].dtype)
print('target keys:')
for k in tg.keys():
    print(' ', k, tg[k].shape, tg[k].dtype)

print('phase_names:', list(tr['phase_names']))
print('OBS_FIELDS:', OBS_FIELDS)
print('NAMES:', NAMES, 'SHAPES:', SHAPES)
print('NORM keys:', {k: (np.shape(v)) for k, v in NORM.items()})

lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.head())
print(lab.groupby(['file', 'label']).size())

# matched comparison: target episode vs training episode with the same seed
seeds_t = tg['seed']
pn = list(tg['phase_names'])
rows = []
for j, s in enumerate(seeds_t):
    i = int(np.where(tr['seed'] == s)[0][0])
    row = {'seed': int(s), 'tr_succ': bool(tr['success'][i]), 'tg_succ': bool(tg['success'][j]),
           'tr_ret': round(float(tr['episode_return'][i]), 1), 'tg_ret': round(float(tg['episode_return'][j]), 1)}
    for p, name in enumerate(pn):
        row['tr_' + name] = int(tr['phase_first_step'][i, p])
        row['tg_' + name] = int(tg['phase_first_step'][j, p])
    rows.append(row)
cmp = pd.DataFrame(rows)
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 40)
print(cmp.to_string())
```