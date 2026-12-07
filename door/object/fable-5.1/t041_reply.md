HYPOTHESIS: unknown (context was reset; earlier work pointed to the gripper action a[7] and h1 units 186/92 as the relevant pathway, but the notebook is empty so I must re-establish the diagnosis before editing).

The last result shows I was testing edits on W2[7,:] (gripper output row) via units 186 and 92, comparing how often the gripper command is "close" across time windows and task phases in training vs target. The target rollouts show p(a7>0) collapses after step 150 (0.57 vs 0.79 train; 0.55 vs 0.94 train), i.e. during the pull phase the policy stops commanding the gripper closed in the target environment. But I have no notes, so I first re-derive the core facts: success rates, where target episodes diverge from matched training episodes (handle_qpos, hinge_qpos, gripper_qpos, eef-to-handle distance), and what the environment difference is. I'll write everything to /work/notes.md this time. A confirmed diagnosis would show a systematic observable difference (e.g. gripper finger positions or handle geometry) in target episodes starting from the same initial states.

```python
import numpy as np, pandas as pd, os, shutil
np.set_printoptions(precision=3, suppress=True, linewidth=150)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
Otr, Atr, Rtr, Str = tr['obs'], tr['actions'], tr['rewards'], tr['success']
Otg, Atg, Rtg, Stg = tg['obs'], tg['actions'], tg['rewards'], tg['success']
print('train success', Str.mean(), 'n', len(Str), '| target success', Stg.mean(), 'n', len(Stg))
print('train success first 20', Str[:20].astype(int))
print('target success        ', Stg.astype(int))
print('returns train20', Rtr[:20].sum(1).round(0))
print('returns target ', Rtg.sum(1).round(0))
# initial obs identical?
print('max |obs0 diff| train vs target (matched):', np.abs(Otr[:20,0]-Otg[:20,0]).max(axis=0).round(4))
# when do they first diverge in obs?
for i in range(5):
    d = np.abs(Otr[i]-Otg[i]).max(axis=1)
    t = np.argmax(d>1e-4)
    print(f'ep{i}: first obs divergence step {t}, fields:', [OBS_FIELDS_name for OBS_FIELDS_name in []])
    dd = np.abs(Otr[i,t]-Otg[i,t]); print('   top diff idx', np.argsort(-dd)[:6], dd[np.argsort(-dd)[:6]].round(4))
# key timeseries summary
def summ(O, name):
    print(name, 'hinge final', O[:,-1,6].round(2))
    print(name, 'handle max', O[:,:,13].max(1).round(2))
    print(name, 'min dist to handle', np.linalg.norm(O[:,:,10:13],axis=2).min(1).round(3))
    print(name, 'gripper_qpos min/max', O[:,:,60].min(1).round(3), O[:,:,60].max(1).round(3))
summ(Otr[:20],'TR'); summ(Otg,'TG')
```