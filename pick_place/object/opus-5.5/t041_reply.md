HYPOTHESIS: unknown. The earlier context and notes were lost, so I need to rebuild the diagnosis of what differs in the target environment.

The last run (40) only ranked low-variance hidden units and measured how much folding them into biases changes actions. That gives no diagnosis without the earlier context, and the notebook is empty. I will reload both datasets and compare matched seeds. I will check whether step-0 observations are identical, which would mean any difference is in the dynamics rather than in the observations. I will also find the first step where matched trajectories diverge and compare phase timings. Identical step-0 observations with later divergence would point to a dynamics change. A constant offset in some field at step 0 would point to an observation change. I will also start /work/notes.md right away so findings survive.

```python
import numpy as np, pandas as pd, os, json
np.set_printoptions(precision=4, suppress=True, linewidth=150)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
seeds_tg = tg['seed']; print(seeds_tg, tg['success'])
To, Ta = tg['obs'], tg['actions']; Oo, Oa = tr['obs'], tr['actions']
# matched train obs
Om = Oo[seeds_tg]; Am = Oa[seeds_tg]
print('train success for these seeds', tr['success'][seeds_tg].astype(int))
print('step0 obs max abs diff per field:')
for k,s in OBS_FIELDS.items():
    print(k, np.abs(To[:,0,s]-Om[:,0,s]).max().round(5))
# first divergence step
div=[]
for i in range(20):
    d=np.abs(To[i]-Om[i]).max(1)
    div.append(int(np.argmax(d>1e-6)))
print('first divergence step', div)
pn=list(tg['phase_names'])
print(pn)
print('target phase_first_step\n', np.c_[seeds_tg, tg['success'], tg['phase_first_step']])
print('train phase_first_step for same seeds\n', np.c_[seeds_tg, tr['success'][seeds_tg], tr['phase_first_step'][seeds_tg]])
```