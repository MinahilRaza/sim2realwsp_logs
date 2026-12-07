HYPOTHESIS: unknown

No results yet, so I am starting with the data. The first step loads the training and target rollouts and the policy shapes. It compares the matched episodes (same seed) on success, return and the first step of each phase. This should show in which phase the target episodes go wrong: reaching, grasping, lifting or holding. That tells me which part of the environment (for example the pot's mass, friction, actuator gain or sensor offsets) to look at next. I will also check whether a /work/notes.md exists from an earlier session.

```python
import numpy as np, pandas as pd, os, json
np.set_printoptions(precision=3, suppress=True, linewidth=160)
print(os.path.exists('/work/notes.md') and open('/work/notes.md').read())
tr = dict(np.load('/data/train_rollouts.npz', allow_pickle=True))
tg = dict(np.load('/data/target_rollouts.npz', allow_pickle=True))
for k,v in tg.items(): print(k, v.shape, v.dtype)
print(SHAPES)
print({k:(v.start,v.stop) for k,v in OBS_FIELDS.items()})
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.to_string())
```