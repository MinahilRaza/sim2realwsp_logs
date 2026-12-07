HYPOTHESIS: unknown

I have not looked at the data yet. First I'll check what is in the kernel and compare the target rollouts with the matched training rollouts: success rates, returns, and which observation fields differ. Fields that behave differently in the target would point to the environment change. I will also start the notes file.

```python
import numpy as np, pandas as pd, os
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print({k: tr[k].shape for k in tr.files})
print({k: tg[k].shape for k in tg.files})
print("train success", tr['success'].mean(), "target success", tg['success'].mean())
print("train ret", tr['episode_return'].mean(), "target ret", tg['episode_return'].mean())
print("matched train ret (first 20):", tr['episode_return'][:20].round(0))
print("target ret:", tg['episode_return'].round(0))
print("train succ first 20:", tr['success'][:20].astype(int))
print("target succ:", tg['success'].astype(int))
print(edited())
print(OBS_FIELDS)
os.makedirs('/work', exist_ok=True)
open('/work/notes.md','a').write("# Notes\n- started diagnosis\n")
```