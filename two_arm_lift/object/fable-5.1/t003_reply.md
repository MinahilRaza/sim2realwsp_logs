HYPOTHESIS: the target environment changes the pot itself (its pose/geometry at step 0 already differs by ~1.4-2.8 cm for the same seed), so the handles are not where the policy expects and robot0's reach/grasp fails.

The arms start identically (joint pos/vel differ by 0 at step 0), but the pot-related observations already differ at step 0 by up to 2.8 cm for the same seed — the only thing that can differ before any action is the object. The first action also differs by ~0.25-0.39, so the policy reacts to this changed object observation from the very first step. I will now identify exactly which observation indices differ at step 0 (pot_pos x/y/z, quat, handle positions, gripper-to-handle vectors) and how consistently across the 20 seeds; a constant offset in pot z or in handle positions would indicate a different pot size/height, while a rotation difference would indicate changed initial orientation.

```python
import numpy as np, os, pandas as pd
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
O_tr, O_tg, A_tr, A_tg = tr['obs'], tg['obs'], tr['actions'], tg['actions']
seeds_tg = tg['seed']
names = np.array(sum([[f'{n}[{i}]' for i in range(sl.stop-sl.start)] for n, sl in OBS_FIELDS.items()], []))
D0 = np.array([O_tg[k,0]-O_tr[s,0] for k,s in enumerate(seeds_tg)])
idx = np.where(np.abs(D0).max(0) > 1e-6)[0]
for i in idx:
    print(f'{i:3d} {names[i]:28s} mean diff {D0[:,i].mean():+.4f} std {D0[:,i].std():.4f} min {D0[:,i].min():+.4f} max {D0[:,i].max():+.4f}')
print('train step0 pot_pos z', O_tr[:,0,2].mean(), 'target', O_tg[:,0,2].mean())
print('train handle0 z', O_tr[:,0,9].mean(), 'target', O_tg[:,0,9].mean())
print('train handle1 z', O_tr[:,0,12].mean(), 'target', O_tg[:,0,12].mean())
# handle separation
sep_tr = np.linalg.norm(O_tr[:,0,7:10]-O_tr[:,0,10:13],axis=1); sep_tg = np.linalg.norm(O_tg[:,0,7:10]-O_tg[:,0,10:13],axis=1)
print('handle separation train', sep_tr.mean(), 'target', sep_tg.mean())
# handle to pot center distance
print('h0-pot train', np.linalg.norm(O_tr[:,0,7:10]-O_tr[:,0,0:3],axis=1).mean(), 'target', np.linalg.norm(O_tg[:,0,7:10]-O_tg[:,0,0:3],axis=1).mean())
```