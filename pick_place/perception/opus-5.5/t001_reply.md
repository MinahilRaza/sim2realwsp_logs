HYPOTHESIS: unknown

Nothing has run yet, so I have no evidence. First I will load the data and the policy and check what the notes file holds. I will compare target and training rollouts on matched seeds: success, when each phase is first reached, and returns. This should show at which phase the target episodes fail: reach, grasp, lift, carry or place. A clear phase-specific divergence on matched seeds would point to a physical difference, for example gripper strength, carton mass, gains or a sensor offset. No divergence would mean I need to look at the raw observations next.

```python
import numpy as np, pandas as pd, os
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'no notes')
tr = dict(np.load('/data/train_rollouts.npz', allow_pickle=True))
tg = dict(np.load('/data/target_rollouts.npz', allow_pickle=True))
for k,v in tg.items(): print(k, v.shape, v.dtype)
print(tg['phase_names'])
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.head())
seeds = tg['seed']
print(seeds, tg['success'])
pn = list(tg['phase_names'])
df = pd.DataFrame({'seed':seeds,'tg_succ':tg['success'],'tr_succ':tr['success'][seeds],
                   'tg_ret':tg['episode_return'].round(1),'tr_ret':tr['episode_return'][seeds].round(1)})
for i,p in enumerate(pn):
    df['tg_'+p]=tg['phase_first_step'][:,i]; df['tr_'+p]=tr['phase_first_step'][seeds,i]
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
print(df)
print('train success', tr['success'].mean())
print(SHAPES, NORM.keys() if isinstance(NORM,dict) else NORM)
```