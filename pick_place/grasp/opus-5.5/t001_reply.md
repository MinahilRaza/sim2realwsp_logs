HYPOTHESIS: unknown

Nothing has run yet, so I have no evidence about the target environment. I'll start by loading the data and the rollout labels. Then I'll compare phase timing and outcomes between matched training and target episodes (same seeds) to see which phase the target failures stall in. If the failures cluster in one phase (for example grasp or lift), that points to a physical difference such as object mass, friction or actuator gain, which I can test next.

```python
import numpy as np, pandas as pd, os
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print({k: tr[k].shape for k in tr.files})
print({k: tg[k].shape for k in tg.files})
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab[lab.file.str.contains('target')].to_string())
tr_seed = tr['seed']; tg_seed = tg['seed']
print(tg_seed)
# matched train episodes
idx = [int(np.where(tr_seed==s)[0][0]) for s in tg_seed]
print(pd.DataFrame({'seed':tg_seed,'tg_succ':tg['success'],'tr_succ':tr['success'][idx],
                    'tg_ret':tg['episode_return'].round(1),'tr_ret':tr['episode_return'][idx].round(1)}).to_string())
print(os.path.exists('/work/notes.md'))
```