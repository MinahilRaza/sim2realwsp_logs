HYPOTHESIS: unknown. I have not looked at the data yet.

First I'll load both rollout sets and the labels, then compare matched target and training episodes (same seeds) phase by phase. I want to see where target episodes diverge: reach, grasp, lift, carry, place or release. I'll also look at overall action and observation statistics, which may show a systematic shift such as a dynamics change or an offset in an observation. A clear phase where target failures depart from their matched training episodes would point to the mechanism. Similar phase timing combined with a failing final state would point to something late in the episode, such as release or drift.

```python
import numpy as np, pandas as pd, os
tr = dict(np.load('/data/train_rollouts.npz', allow_pickle=True))
tg = dict(np.load('/data/target_rollouts.npz', allow_pickle=True))
lab = pd.read_csv('/data/rollout_labels.csv')
print({k:(v.shape, v.dtype) for k,v in tg.items()})
print(lab.head(3).to_string())
print(tg['phase_names'], tg['seed'])
print("target success", tg['success'].astype(int))
print("train success for those seeds", tr['success'][tg['seed']].astype(int))
pfs_t = tg['phase_first_step']; pfs_r = tr['phase_first_step'][tg['seed']]
for i,s in enumerate(tg['seed']):
    print(s, int(tg['success'][i]), pfs_t[i], '| train', int(tr['success'][s]), pfs_r[i], round(float(tg['episode_return'][i]),1), round(float(tr['episode_return'][s]),1))
print(OBS_FIELDS)
os.path.exists('/work/notes.md') and print(open('/work/notes.md').read())
```