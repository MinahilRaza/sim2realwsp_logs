HYPOTHESIS: unknown

Nothing has been run yet, so I have no evidence about what differs in the target environment. I will start by loading both rollout files and the label table, then compare matched episodes (same seed, same initial state) between training and target: success, return, and the first step at which each phase is reached. This should show at which phase the target episodes break down (reach, grasp, lift, or hold), which narrows where to look for the physical difference. A hypothesis about, for example, a heavier pot would be supported if grasps happen on time but lift or success comes late or never; a difference in arm dynamics would show up earlier, already in the reach phase.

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

phase_names = [str(p) for p in tr['phase_names']]
print('phases:', phase_names)

tr_seed = tr['seed'].astype(int); tg_seed = tg['seed'].astype(int)
print('target seeds:', tg_seed.tolist())
print('train success rate: %.2f  mean return %.1f' % (tr['success'].mean(), tr['episode_return'].mean()))
print('target (selected) success rate: %.2f  mean return %.1f' % (tg['success'].mean(), tg['episode_return'].mean()))

# matched comparison, per seed
rows = []
for i, s in enumerate(tg_seed):
    j = int(np.where(tr_seed == s)[0][0])
    r = {'seed': s, 'tr_succ': int(tr['success'][j]), 'tg_succ': int(tg['success'][i]),
         'tr_ret': round(float(tr['episode_return'][j]), 1), 'tg_ret': round(float(tg['episode_return'][i]), 1)}
    for p, name in enumerate(phase_names):
        r['tr_' + name] = int(tr['phase_first_step'][j, p])
        r['tg_' + name] = int(tg['phase_first_step'][i, p])
    rows.append(r)
df = pd.DataFrame(rows)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(df.to_string(index=False))

# fraction of time each phase holds, train (matched seeds) vs target
jm = [int(np.where(tr_seed == s)[0][0]) for s in tg_seed]
print('\nshare of steps each phase holds (matched train vs target):')
for p, name in enumerate(phase_names):
    print('  %-8s train %.3f   target %.3f   target-succ %.3f   target-fail %.3f' % (
        name, tr['phases'][jm][:, :, p].mean(), tg['phases'][:, :, p].mean(),
        tg['phases'][tg['success'].astype(bool)][:, :, p].mean(),
        tg['phases'][~tg['success'].astype(bool)][:, :, p].mean()))

print(open('/data/rollout_labels.csv').read()[:1500])
```