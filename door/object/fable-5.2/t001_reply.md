HYPOTHESIS: unknown

Nothing has been run yet, so I have no evidence about what differs in the target environment. I will start by loading both rollout files and comparing success rates, returns, and the final door and handle angles for the matched episodes 0-19. This shows whether the failure is in reaching, turning the handle, or pulling the door open. The next step after that is to compare observation statistics per field between the two environments to look for a shifted input or changed dynamics.

```python
import numpy as np, pandas as pd
np.set_printoptions(precision=3, suppress=True, linewidth=200)

tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print('keys', tr.files)
for name, d in [('train', tr), ('target', tg)]:
    print(name, 'obs', d['obs'].shape, 'actions', d['actions'].shape,
          'success rate', d['success'].mean(), 'mean return', d['episode_return'].mean())

print('OBS_FIELDS', OBS_FIELDS)
print('NAMES', NAMES, 'SHAPES', SHAPES)

sl = OBS_FIELDS
hinge = sl['hinge_qpos']; hq = sl['handle_qpos']
print('\nmatched episodes 0..19')
rows = []
for i in range(20):
    rows.append(dict(ep=i,
        tr_succ=int(tr['success'][i]), tg_succ=int(tg['success'][i]),
        tr_ret=float(tr['episode_return'][i]), tg_ret=float(tg['episode_return'][i]),
        tr_hinge_end=float(tr['obs'][i, -1, hinge][0]), tg_hinge_end=float(tg['obs'][i, -1, hinge][0]),
        tr_hinge_max=float(tr['obs'][i, :, hinge].max()), tg_hinge_max=float(tg['obs'][i, :, hinge].max()),
        tr_handle_max=float(np.abs(tr['obs'][i, :, hq]).max()), tg_handle_max=float(np.abs(tg['obs'][i, :, hq]).max()),
        tr_dmin=float(np.linalg.norm(tr['obs'][i, :, sl['handle_to_eef_pos']], axis=-1).min()),
        tg_dmin=float(np.linalg.norm(tg['obs'][i, :, sl['handle_to_eef_pos']], axis=-1).min())))
df = pd.DataFrame(rows)
print(df.to_string(index=False))
print(pd.read_csv('/data/rollout_labels.csv').head())
```