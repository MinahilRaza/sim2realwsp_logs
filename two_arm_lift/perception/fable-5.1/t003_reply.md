HYPOTHESIS: unknown

The kernel was restarted, so I reload the data and redo the step-0 per-field comparison between matched training/target episodes. A systematic mean offset with small spread across the 20 pairs would indicate a deterministic geometric change in the target environment (e.g. pot/handle geometry, robot base, table), whereas a zero-mean difference with spread would indicate a different random draw or dynamic noise. I will also save a first note file.

```python
import os, numpy as np, pandas as pd
np.set_printoptions(precision=4, suppress=True, linewidth=200)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
seeds = tg['seed']
names = list(OBS_FIELDS.keys())
D = np.array([tg['obs'][k][0]-tr['obs'][s][0] for k, s in enumerate(seeds)])
for n in names:
    sl = OBS_FIELDS[n]
    print(f"{n:22s} mean {D[:,sl].mean(0)}  std {D[:,sl].std(0)}")
open('/work/notes.md','w').write("# Notes\n- run1-2: target 20 eps (10 succ/10 fail selected). Failures mostly lack grasp0 (robot0 never grasps) while grasp1 ok.\n- initial obs differ up to 0.016 between matched train/target episodes.\n")
```