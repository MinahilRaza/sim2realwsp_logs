HYPOTHESIS: unknown

I have not looked at the data yet. First I'll check the files, the notes, and the basic outcome differences between training and target rollouts (success rates, returns, and how observations and actions differ in matched episodes). If the target differs in some observation channel or in the dynamics, that should show up as a shift in specific fields or in how actions map to joint changes.

```python
import numpy as np, pandas as pd, os
print(os.listdir('/data'), os.listdir('/work'))
if os.path.exists('/work/notes.md'): print(open('/work/notes.md').read())
tr = np.load('/data/train_rollouts.npz'); tg = np.load('/data/target_rollouts.npz')
print({k: tr[k].shape for k in tr.files})
print("train success", tr['success'].mean(), "target success", tg['success'].mean())
print("train ret", tr['episode_return'].mean(), "target ret", tg['episode_return'].mean())
print("matched train success on 0..19:", tr['success'][:20].mean(), tr['episode_return'][:20].round(0))
print("target ret:", tg['episode_return'].round(0), tg['success'].astype(int))
print(OBS_FIELDS)
print(NORM.keys() if hasattr(NORM,'keys') else NORM)
```