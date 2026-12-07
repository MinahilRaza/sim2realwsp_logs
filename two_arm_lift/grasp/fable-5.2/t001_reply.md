HYPOTHESIS: unknown

Nothing has been run yet, so I have no results to interpret. I will start by loading both rollout files and the label table, then compare success, returns and phase timing between the matched training and target episodes. This should show at which phase the target episodes diverge (reach, grasp, lift or hold). Once I know the phase, I can look at the observations and actions around it to infer what physical property changed. A hypothesis will be confirmed or refuted only after that comparison.

```python
import numpy as np, pandas as pd
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
for k in tr.files:
    print(k, tr[k].shape, tg[k].shape)
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.head())
print(lab[lab.file.str.contains('target')].to_string())
seeds = tg['seed']
print(lab[(lab.file.str.contains('train')) & (lab.seed.isin(seeds))].to_string())
print(NAMES, SHAPES)
print(NORM.keys() if hasattr(NORM,'keys') else NORM)
```