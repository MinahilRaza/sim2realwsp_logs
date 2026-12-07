HYPOTHESIS: unknown

My last reply contained two code blocks, so nothing ran. I have no findings yet. This block loads the training and target rollouts and prints success rates, returns and the phase first-step table for matched episodes 0-19. The comparison should show which phase breaks in the target environment. If the target episodes stall early (for example never reaching grasp), the cause is likely in the arm or gripper dynamics. If they stall late (for example after lift), the cause is more likely the carton, the bin, or the carry/place phase.

```python
import numpy as np, pandas as pd
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
print(tr['obs'].shape, tg['obs'].shape)
print("train success", tr['success'].mean(), "target success", tg['success'].mean())
print("train return", tr['episode_return'].mean(), "target return", tg['episode_return'].mean())
print("train first 20 success", tr['success'][:20].mean(), tr['episode_return'][:20].mean())
names = list(tr['phase_names'])
print(names)
pf_tr = tr['phase_first_step']; pf_tg = tg['phase_first_step']
for i in range(20):
    print(i, 'train', pf_tr[i], tr['success'][i], round(float(tr['episode_return'][i]),1), '| target', pf_tg[i], tg['success'][i], round(float(tg['episode_return'][i]),1))
print(OBS_FIELDS)
```