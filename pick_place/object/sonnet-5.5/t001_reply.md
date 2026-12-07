HYPOTHESIS: unknown

I haven't looked at the data yet. First I'll load the target and training rollouts and compare them: which phases the target episodes reach and where they stall, plus any shift in observation or action statistics between matched seeds. I'll also check for notes left over from an earlier session. If a phase fails systematically, or an observation channel shows a consistent offset or lag relative to training, that points to the environmental difference.

```python
import numpy as np, pandas as pd, os
print(os.listdir('/work'))
if os.path.exists('/work/notes.md'):
    print(open('/work/notes.md').read())
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print({k: tr[k].shape for k in tr.files})
print({k: tg[k].shape for k in tg.files})
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.to_string())
print(list(OBS_FIELDS.items()))
print(NORM.keys() if hasattr(NORM,'keys') else NORM)
```