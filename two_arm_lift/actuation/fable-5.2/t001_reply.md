HYPOTHESIS: unknown

No results yet, as this is the first step. I will load the training and target rollouts and the label table, then compare matched episodes (same seed, same initial state) on success, return and the first step at which each phase is reached. That should show where in the reach / grasp / lift sequence the target episodes fall behind. I will also check whether the initial observations really match between the two environments and print basic action and observation statistics for both. A consistent difference in one phase (for example grasps made but no lift, or lifts that are later lost) would point to the kind of environment change to look for next.

```python
import numpy as np, pandas as pd
np.set_printoptions(precision=3, suppress=True, linewidth=200)

tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print('train keys:', list(tr.keys()))
for k in tr.keys():
    print(k, tr[k].shape, tg[k].shape)

lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.head(3).to_string())
print(lab.columns.tolist())

pn = [str(p) for p in tr['phase_names']]
print('phases:', pn)
seeds_t = tg['seed'].astype(int)
print('target seeds:', seeds_t)

# matched comparison: target episode vs training episode with same seed
rows = []
for i, s in enumerate(seeds_t):
    j = int(np.where(tr['seed'].astype(int) == s)[0][0])
    r = {'seed': s, 'tr_succ': bool(tr['success'][j]), 'tg_succ': bool(tg['success'][i]),
         'tr_ret': float(tr['episode_return'][j]), 'tg_ret': float(tg['episode_return'][i])}
    for p, name in enumerate(pn):
        r['tr_' + name] = int(tr['phase_first_step'][j, p])
        r['tg_' + name] = int(tg['phase_first_step'][i, p])
    rows.append(r)
cmp = pd.DataFrame(rows)
print(cmp.to_string())

# initial observation match
j_idx = np.array([int(np.where(tr['seed'].astype(int) == s)[0][0]) for s in seeds_t])
d0 = np.abs(tr['obs'][j_idx, 0] - tg['obs'][:, 0]).max(axis=1)
print('max |obs0 diff| per matched episode:', d0)

# fraction of time in each phase, train vs target
print('phase occupancy train :', tr['phases'].mean(axis=(0, 1)))
print('phase occupancy target:', tg['phases'].mean(axis=(0, 1)))
print('phase occupancy target succ:', tg['phases'][tg['success'].astype(bool)].mean(axis=(0, 1)))
print('phase occupancy target fail:', tg['phases'][~tg['success'].astype(bool)].mean(axis=(0, 1)))

# action stats
print('train action mean:', tr['actions'].mean(axis=(0, 1)))
print('target action mean:', tg['actions'].mean(axis=(0, 1)))
print('train |action| sat frac:', (np.abs(tr['actions']) >= 0.999).mean(axis=(0, 1)))
print('target |action| sat frac:', (np.abs(tg['actions']) >= 0.999).mean(axis=(0, 1)))
```