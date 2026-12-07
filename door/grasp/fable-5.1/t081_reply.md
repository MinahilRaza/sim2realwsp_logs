HYPOTHESIS: unknown (context was reset; previous findings are lost, so I must re-diagnose from the data before editing)

The notebook is empty, so I have to rebuild the diagnosis. The last printed table looks like a per-hidden-unit analysis (units 0, 5, 103, ...) scoring correlation with task phases (approach / early / late / "fist" / "stuck"), but I no longer know what the failure mode was. I will first recompute the basic comparison: success rates, episode returns, and matched-episode trajectories of hinge_qpos, handle_qpos, handle_to_eef distance, gripper state and actions in training vs target, to see at which phase the target episodes diverge and what in the observations differs (e.g. door position, handle geometry, latch/handle dynamics). I will also start writing notes immediately so this does not happen again.

```python
import numpy as np, pandas as pd, os, json
np.set_printoptions(precision=3, suppress=True, linewidth=150)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
otr, atr, rtr = tr['obs'], tr['actions'], tr['rewards']
otg, atg, rtg = tg['obs'], tg['actions'], tg['rewards']
print('train success', tr['success'].mean(), 'target success', tg['success'].mean())
print('train return', tr['episode_return'].mean().round(1), 'target return', tg['episode_return'].mean().round(1))
print('target per-episode success', tg['success'].astype(int))
print('target returns', tg['episode_return'].round(0))
print('train returns first 20', tr['episode_return'][:20].round(0))
F = {k: v for k, v in OBS_FIELDS.items()}
def fld(o, name): return o[..., F[name]]
# key signals over time, averaged over episodes, at several timesteps
ts = [0, 25, 50, 75, 100, 150, 200, 300, 499]
for name in ['hinge_qpos', 'handle_qpos']:
    print(name, 'train', fld(otr[:20], name)[:, ts, 0].mean(0).round(3))
    print(name, 'target', fld(otg, name)[:, ts, 0].mean(0).round(3))
d_tr = np.linalg.norm(fld(otr[:20], 'handle_to_eef_pos'), axis=-1)
d_tg = np.linalg.norm(fld(otg, 'handle_to_eef_pos'), axis=-1)
print('dist train', d_tr[:, ts].mean(0).round(3)); print('dist target', d_tg[:, ts].mean(0).round(3))
print('gripper_qpos train', fld(otr[:20], 'gripper_qpos')[:, ts, 0].mean(0).round(3))
print('gripper_qpos target', fld(otg, 'gripper_qpos')[:, ts, 0].mean(0).round(3))
# initial observations identical?
print('init obs max abs diff (matched eps):', np.abs(otr[:20, 0] - otg[:, 0]).max(0).round(4))
```