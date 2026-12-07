HYPOTHESIS: unknown (context was reset; notes are empty, so I must re-establish the diagnosis from the data before editing).

The previous output compared a recorded rollout with some surrogate trace, but without notes I cannot rely on it. I will restart the diagnosis compactly: load both rollout files, compare matched episodes (target i vs training i) on success, phase onsets, and where observations first diverge, to identify what differs in the target environment. I will write findings to /work/notes.md immediately so that the context is preserved from now on. If the target environment differs in dynamics (e.g. object mass, friction, gripper behaviour) I expect divergence at a specific phase (e.g. grasp/lift); if it differs in observation, divergence should appear already at step 0.

```python
import numpy as np, pandas as pd, os
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
print('phase names', tr['phase_names'])
print('train success rate', tr['success'].mean(), ' target success rate', tg['success'].mean())
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.head())
# matched episodes
pf_tr = tr['phase_first_step'][:20]; pf_tg = tg['phase_first_step']
print('ep | train succ/phases | target succ/phases')
for i in range(20):
    print(i, int(tr['success'][i]), pf_tr[i], '|', int(tg['success'][i]), pf_tg[i], ' ret', round(float(tr['episode_return'][i]),1), round(float(tg['episode_return'][i]),1))
# where observations diverge
otr = tr['obs'][:20]; otg = tg['obs']
d = np.abs(otr-otg)  # [20,500,64]
print('step0 max abs diff per field group:')
for k,v in OBS_FIELDS.items():
    print(k, np.round(d[:,0,v].max(),4), 'step1', np.round(d[:,1,v].max(),4), 'step5', np.round(d[:,5,v].max(),4))
```