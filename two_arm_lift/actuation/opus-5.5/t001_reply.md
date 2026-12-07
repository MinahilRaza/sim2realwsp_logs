HYPOTHESIS: unknown. I have not looked at the data yet.

This is the first step, so there are no results yet. I will first check whether /work/notes.md exists from an earlier session. Then I will load both rollout files and the policy weights, and compare the matched target and training episodes: success, return and the first step of each phase. That shows in which phase the target episodes break down (reach, grasp, lift or hold). A difference that shows up in a specific phase (for example, grasps happen but lifts fail) would point to a physical change such as mass or friction. Failures right from the start would point to an observation or actuation change.

```python
import os, numpy as np, pandas as pd
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'no notes')
print(os.listdir('/data'), os.listdir('/work'))
tr = dict(np.load('/data/train_rollouts.npz', allow_pickle=True))
tg = dict(np.load('/data/target_rollouts.npz', allow_pickle=True))
for k,v in tg.items(): print(k, v.shape, v.dtype)
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab[lab.file.str.contains('target')].to_string())
print(lab[lab.file.str.contains('train')].head(20).to_string())
```