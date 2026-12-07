HYPOTHESIS: unknown

Nothing has been run yet. First I'll load both rollout files and the label table, check the policy shapes, and look at any existing notes. Then I'll compare phase reach rates and first-step timings between training and target episodes with the same seed. That should show where in the task sequence (reach, grasp, lift, carry, place) the target failures begin. A clear divergence at one phase, such as grasp onset or lift height, would point to the physical difference to look at next.

```python
import numpy as np, pandas as pd, os, json
print(os.listdir('/data'), os.listdir('/work'))
if os.path.exists('/work/notes.md'):
    print(open('/work/notes.md').read())
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print({k: tr[k].shape for k in tr.files})
print({k: tg[k].shape for k in tg.files})
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab[lab.file.str.contains('target')].to_string())
print(SHAPES)
print(OBS_FIELDS)
```