HYPOTHESIS: unknown

Nothing has run yet, so I have no evidence about the target environment. First I'll load both rollout sets, the labels and the policy weights. Then I'll compare matched episodes (same seed) between training and target: phase timings, success, and whether the carton's initial state matches. If target episodes show different carton positions or masses at the same seeds, or different joint responses to similar actions, that points to a physics or dynamics change. A change in what the policy outputs for the same situation would point to an observation difference instead.

```python
import numpy as np, pandas as pd, os
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print({k: tr[k].shape for k in tr.files})
print({k: tg[k].shape for k in tg.files})
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.head())
print(OBS_FIELDS)
print(NORM.keys() if hasattr(NORM,'keys') else NORM)
print(tg['seed'], tg['success'])
print(tg['phase_first_step'])
tr_seeds = tr['seed']
idx = [list(tr_seeds).index(s) for s in tg['seed']]
print(tr['success'][idx])
print(tr['phase_first_step'][idx])
print(os.path.exists('/work/notes.md'))
```