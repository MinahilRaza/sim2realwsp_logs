HYPOTHESIS: unknown

I'm starting fresh, so I need to understand the data before forming a hypothesis. First I'll check whether /work/notes.md exists from a previous session, then load both rollout files. I'll compare the success rates and per-phase first-step timings between the 20 target episodes and their matched training episodes (same seeds). That should show at which phase of the task the target episodes start to diverge (reach, grasp, or lift). A divergence in the lift or hold phase would point to a dynamics change such as pot mass or friction. A divergence in reach would point to a kinematic or observation change.

```python
import os, numpy as np, pandas as pd
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'no notes')
print(os.listdir('/work'))
tr = dict(np.load('/data/train_rollouts.npz', allow_pickle=True))
tg = dict(np.load('/data/target_rollouts.npz', allow_pickle=True))
for k,v in tg.items(): print(k, v.shape, v.dtype)
print(tg['phase_names'])
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab[lab.file.str.contains('target')].to_string())
print(lab[lab.file.str.contains('train')].head(20).to_string())
```