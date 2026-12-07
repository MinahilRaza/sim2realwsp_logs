HYPOTHESIS: unknown

Nothing has run yet, so I have no evidence about the target environment. First I'll check whether /work/notes.md holds findings from an earlier session. Then I'll load both rollout files and compare matched episodes (same seeds): phase first-steps, success, and returns. The goal is to find where target behaviour departs from training, whether in reaching, grasping, lifting, or holding. A clear phase where target episodes diverge from their matched training episodes would point to a candidate environment difference (e.g. pot mass, friction, gains, or an observation offset).

```python
import os, numpy as np, pandas as pd
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'no notes')
print(os.listdir('/work'), edited())
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
for k in tr.files:
    print(k, tr[k].shape, tg[k].shape)
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab[lab.file.str.contains('target')].to_string())
tseeds = tg['seed']
print(lab[(lab.file.str.contains('train')) & (lab.seed.isin(tseeds))].to_string())
```