HYPOTHESIS: unknown

I haven't looked at the data yet. First I'll check what is in /work and /data, then compare target and training rollouts on matched episodes: success, returns, which phase fails, and which observation fields or actions differ. Any systematic difference (such as an offset, a delay, a scale change or a different dynamic) should show up in these comparisons. If the target failures come from a specific phase, such as reaching, turning the handle or pulling, that narrows the cause.

```python
import os, numpy as np, pandas as pd
print(os.listdir('/data'), os.listdir('/work'))
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'no notes')
tr = np.load('/data/train_rollouts.npz'); tg = np.load('/data/target_rollouts.npz')
print({k: tr[k].shape for k in tr.files})
print(pd.read_csv('/data/rollout_labels.csv').groupby(['file','label']).episode_return.agg(['count','mean']))
print(OBS_FIELDS)
print(tr['success'].mean(), tg['success'].mean())
print(tg['success'].astype(int), tg['episode_return'].round(0))
print(tr['success'][:20].astype(int), tr['episode_return'][:20].round(0))
```