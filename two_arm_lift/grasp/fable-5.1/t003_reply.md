HYPOTHESIS: The target environment differs on robot0's gripper (its fingers respond more slowly/weakly to the same gripper command: finger velocity at step 1 is 0.0135 vs 0.0283 m/s in training while all arm-joint channels are identical), so robot0's grasp is delayed or weak and the pot slips from robot0's handle.

The restart lost the kernel, so I reload. The first divergence between matched episodes is at step 1 and only in robot0_gripper_qpos/qvel (robot1 and all arm joints identical to 1e-5), which localises the environment change to robot0's gripper actuation. Failures fit this: grasp0 is late (seeds 14, 65, 72, 11) or lost later (56, 73, 79: success at ~80 then lost). Now I will trace robot0's and robot1's gripper finger positions over time against the gripper commands in matched episodes to characterise the change (slower closing? smaller max closing force? different open/close range?) and check whether the grasp0 contact is intermittent in the target.

```python
import numpy as np, os, pandas as pd
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
seeds_tg = tg['seed']
F = OBS_FIELDS
def fld(obs, name): return obs[..., F[name]]
notes = """# Notes (WSP pot-lift, Franka two-arm)
## Run 1-2 findings
- Target 20 eps: 10 succ/10 fail (selected). Matched seeds: train phases vs target phases differ.
- First obs divergence at step 1 ONLY in robot0_gripper_qpos/qvel (train qvel -0.0283, target -0.0135 for seed 0; all arm joints and robot1 identical at step1).
  => environment change is robot0's gripper actuation (slower/weaker).
- Failures: grasp0 delayed (seeds 14,65,72,11) or success reached ~step 80 then lost (56,73,79,68).
"""
open('/work/notes.md','w').write(notes)
# compare gripper trajectories for a few seeds
np.set_printoptions(precision=4, suppress=True, linewidth=200)
for i, s in enumerate([0, 7, 9]):
    j = list(seeds_tg).index(s)
    print('seed', s)
    print(' step   a0grip  tr_g0q   tg_g0q   | a1grip  tr_g1q  tg_g1q')
    for t in [0,1,2,3,5,8,10,15,20,25,30,35,40,45,50,60,80,100,150,200,300,400,499]:
        print(f"{t:4d}  {tr['actions'][s][t,7]:7.3f} {fld(tr['obs'][s],'robot0_gripper_qpos')[t,0]:8.4f} {fld(tg['obs'][j],'robot0_gripper_qpos')[t,0]:8.4f}  | {tr['actions'][s][t,15]:7.3f} {fld(tr['obs'][s],'robot1_gripper_qpos')[t,0]:8.4f} {fld(tg['obs'][j],'robot1_gripper_qpos')[t,0]:8.4f}   tg_a0grip {tg['actions'][j][t,7]:6.3f}")
```