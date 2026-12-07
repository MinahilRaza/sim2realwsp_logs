HYPOTHESIS: unknown

Nothing has been run yet, so I have no evidence about the target environment. I will start by loading both rollout files and the label table, then compare the matched episodes (same seeds) phase by phase: when reach, grasp, lift and success first occur, and how returns differ. This shows at which stage the target failures diverge from training, which narrows the possible causes (reaching, gripping, lifting or holding). I will also print the weight shapes and normalisation constants to confirm the setup matches the description. No hypothesis can be confirmed or refuted until I see where the failures happen.

```python
import numpy as np, pandas as pd
np.set_printoptions(precision=3, suppress=True, linewidth=200)

tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print('train keys:', {k: tr[k].shape for k in tr.files})
print('target keys:', {k: tg[k].shape for k in tg.files})
print('phase_names:', list(tr['phase_names']))
print('NAMES:', NAMES, 'SHAPES:', SHAPES)
print('NORM keys:', {k: (np.shape(v)) for k, v in NORM.items()})

seeds_tg = tg['seed'].astype(int)
seeds_tr = tr['seed'].astype(int)
print('target seeds:', seeds_tg)
print('train success rate:', tr['success'].mean(), ' target (selected) success:', tg['success'].mean())

# matched comparison per episode
rows = []
for i, s in enumerate(seeds_tg):
    j = int(np.where(seeds_tr == s)[0][0])
    rows.append(dict(seed=s,
                     tr_succ=int(tr['success'][j]), tg_succ=int(tg['success'][i]),
                     tr_ret=round(float(tr['episode_return'][j]), 1), tg_ret=round(float(tg['episode_return'][i]), 1),
                     **{f'tr_{n}': int(tr['phase_first_step'][j][k]) for k, n in enumerate(tr['phase_names'])},
                     **{f'tg_{n}': int(tg['phase_first_step'][i][k]) for k, n in enumerate(tg['phase_names'])}))
df = pd.DataFrame(rows)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(df.to_string(index=False))

# share of steps in each phase, target successes vs failures vs matched train
pn = list(tg['phase_names'])
print('\nfraction of steps in each phase')
print('target fail :', tg['phases'][tg['success'] == 0].mean(axis=(0, 1)))
print('target succ :', tg['phases'][tg['success'] == 1].mean(axis=(0, 1)))
idx = [int(np.where(seeds_tr == s)[0][0]) for s in seeds_tg]
print('train matched:', tr['phases'][idx].mean(axis=(0, 1)))
print(pd.read_csv('/data/rollout_labels.csv').head())
```