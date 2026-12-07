HYPOTHESIS: unknown

Nothing has been run yet. First I will check for earlier notes in /work/notes.md, in case this session was restarted. Then I will load both rollout files and the labels, and compare the matched target and training episodes (same seeds) phase by phase. I want to see where the target failures diverge: reach, grasp, lift, or holding the pot up. A clear phase where target episodes fall behind their training twins would point to the kind of environment change involved, such as dynamics, object mass or observation offsets.

```python
import os, numpy as np, pandas as pd
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'no notes')
print(os.listdir('/data'), os.listdir('/work'))
tr = dict(np.load('/data/train_rollouts.npz', allow_pickle=True))
tg = dict(np.load('/data/target_rollouts.npz', allow_pickle=True))
for k,v in tg.items(): print(k, v.shape, v.dtype)
lab = pd.read_csv('/data/rollout_labels.csv')
pd.set_option('display.width',200)
print(lab[lab.file.str.contains('target')].to_string())
```