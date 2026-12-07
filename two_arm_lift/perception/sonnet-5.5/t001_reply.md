HYPOTHESIS: unknown. I have not looked at the data yet.

This is the first step, so there are no results yet. I will check whether /work/notes.md exists from an earlier session. Then I will load the policy, the normalisation constants and both rollout files, and compare the phase timings and returns of the 20 target episodes with their matched training episodes (same seeds). That should show where the target episodes diverge: reach, grasp, lift or hold. The result will point to a first hypothesis about what changed in the environment.

```python
import os, numpy as np, pandas as pd
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'no notes')
print(os.listdir('/work'))
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print({k: tr[k].shape for k in tr.files})
print({k: tg[k].shape for k in tg.files})
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab[lab.file.str.contains('target')].to_string())
```