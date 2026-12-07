HYPOTHESIS: unknown

Nothing has been run yet, so I have no evidence about what differs in the target environment. I will start by loading both rollout files and the label table, then compare success rates, returns and the coarse shape of matched episodes 0-19 (same initial state in both environments). I am looking at where the episodes diverge: reach phase, grasp phase or lift phase, and whether the observations themselves look shifted (for example an offset or scale in some observation field) or whether the dynamics respond differently to the same actions. A difference visible at step 0 would point to an observation change; identical step 0 observations with later divergence would point to dynamics or actuation.

```python
import numpy as np, pandas as pd
np.set_printoptions(precision=4, suppress=True, linewidth=200)

tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print('train keys', list(tr.keys()))
for k in tr.keys():
    print(k, tr[k].shape, tg[k].shape)

lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.groupby('file')['label'].value_counts())
print(lab.groupby('file')['episode_return'].describe())

print('OBS_FIELDS', OBS_FIELDS)
print('NAMES', NAMES, 'SHAPES', SHAPES)
print('NORM keys', {k: np.asarray(v).shape for k, v in NORM.items()})

To, Ta, Tr = tr['obs'], tr['actions'], tr['rewards']
Go, Ga, Gr = tg['obs'], tg['actions'], tg['rewards']
print('train success', tr['success'].mean(), 'target success', tg['success'].mean())
print('train success first 20', tr['success'][:20].astype(int))
print('target success        ', tg['success'].astype(int))
print('train return first 20 ', np.round(tr['episode_return'][:20], 1))
print('target return         ', np.round(tg['episode_return'], 1))

# step-0 observation difference between matched episodes
d0 = np.abs(Go[:, 0, :] - To[:20, 0, :]).max(axis=0)
print('max |obs diff| at step 0 per obs dim:')
for name, sl in OBS_FIELDS.items():
    print(f'  {name:22s}', d0[sl])

# first step at which the matched episodes differ noticeably
for e in range(20):
    diff = np.abs(Go[e] - To[e]).max(axis=1)
    first = np.argmax(diff > 1e-3) if (diff > 1e-3).any() else -1
    print(e, 'first step with obs diff > 1e-3:', first, ' max cube z train/target: %.3f / %.3f' % (To[e, :, 2].max(), Go[e, :, 2].max()))
```