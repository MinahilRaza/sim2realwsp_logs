HYPOTHESIS: unknown

I have not looked at any data yet. First I will load the policy weights and both rollout files, check the labels, and compare success rates and episode returns between the training rollouts and the matched target rollouts. This tells me how often and in which phase the target episodes fail. I will also check /work/notes.md in case there are notes from a previous session. If the target failures cluster in one phase (reach, grasp, or lift), that points to where in the environment the difference lies.

```python
import numpy as np, pandas as pd, os
print(os.path.exists('/work/notes.md'))
if os.path.exists('/work/notes.md'):
    print(open('/work/notes.md').read())
print(NAMES, SHAPES)
print(OBS_FIELDS)
print({k: (np.asarray(v).shape if hasattr(v,'__len__') else v) for k,v in NORM.items()})
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print(tr['obs'].shape, tg['obs'].shape)
print('train success rate', tr['success'].mean(), 'target success rate', tg['success'].mean())
print('train returns (first 20)', np.round(tr['episode_return'][:20],1))
print('target returns', np.round(tg['episode_return'],1))
print('target success', tg['success'].astype(int))
print('train success first20', tr['success'][:20].astype(int))
labels = pd.read_csv('/data/rollout_labels.csv'); print(labels.head()); print(labels.groupby(['file','label']).size())
```