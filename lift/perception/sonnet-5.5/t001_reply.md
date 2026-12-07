HYPOTHESIS: unknown

I have not looked at the data yet. First I'll check the files, the notes file, and how the target rollouts differ from the matched training rollouts (success, return, and which phase fails). I'll also check whether /work/notes.md already exists from an earlier session. If the target episodes fail in a particular phase, such as reaching, grasping or lifting, that will narrow down where to look.

```python
import os, numpy as np, pandas as pd
print(os.listdir('/work'))
if os.path.exists('/work/notes.md'):
    print(open('/work/notes.md').read())
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print({k: tr[k].shape for k in tr.files})
print({k: tg[k].shape for k in tg.files})
print(OBS_FIELDS)
print("train success rate", tr['success'].mean(), "target", tg['success'].mean())
print("train return mean", tr['episode_return'].mean(), "target", tg['episode_return'].mean())
print("matched train success (0..19):", tr['success'][:20].astype(int))
print("target success:", tg['success'].astype(int))
print("matched ret", tr['episode_return'][:20].round(0))
print("target ret", tg['episode_return'].round(0))
print(edited())
```