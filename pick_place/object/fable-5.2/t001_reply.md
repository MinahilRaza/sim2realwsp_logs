HYPOTHESIS: unknown

No results yet. I will start by loading both rollout files and the label table, and comparing matched episodes (same seed) between the training and target environments: which phases are reached and when, the returns, and where the first divergence in observations and actions appears. This first look should tell me whether the failure is in reaching, grasping, lifting, carrying or releasing, which narrows down what physical difference to look for.

```python
import numpy as np, pandas as pd
np.set_printoptions(precision=3, suppress=True, linewidth=200)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
for k in tr.files:
    print(k, tr[k].shape, tg[k].shape)
print('phase_names', tr['phase_names'])
print('OBS_FIELDS', OBS_FIELDS)
print('NAMES', NAMES, 'SHAPES', SHAPES)
print('NORM keys', {k: (np.shape(v)) for k, v in NORM.items()} if isinstance(NORM, dict) else NORM)
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.head())
print(lab[lab.file.str.contains('target')].to_string())
seeds = tg['seed']
print('train success rate', tr['success'].mean())
print('matched train episodes:')
print(lab[(lab.file.str.contains('train')) & (lab.seed.isin(seeds))].to_string())
```