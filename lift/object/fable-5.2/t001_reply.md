HYPOTHESIS: unknown

Nothing has been run yet, so I have no evidence about what differs in the target environment. I will start by loading both rollout files and comparing success rates, episode returns and the reward traces of the matched episodes (target episode i and training episode i start from the same state). I will also look at where in the episode the target runs diverge: reaching, grasping or lifting. This first pass should show whether the failure is a reach problem, a grasp problem or a hold problem, which narrows down which observations and action channels to inspect next.

```python
import numpy as np, pandas as pd
np.set_printoptions(precision=4, suppress=True, linewidth=160)

tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print('train keys:', list(tr.keys()))
for k in tr.keys():
    print(' ', k, tr[k].shape, '| target', tg[k].shape)

print('\nOBS_FIELDS:', OBS_FIELDS)
print('NAMES:', NAMES, 'SHAPES:', SHAPES)

print('\ntrain success rate: %.2f (n=%d), mean return %.1f' % (tr['success'].mean(), len(tr['success']), tr['episode_return'].mean()))
print('target success rate: %.2f (n=%d), mean return %.1f' % (tg['success'].mean(), len(tg['success']), tg['episode_return'].mean()))

# matched episodes 0..19
rows = []
for i in range(20):
    o_tr, o_tg = tr['obs'][i], tg['obs'][i]
    rows.append(dict(
        ep=i, seed_tr=int(tr['seed'][i]), seed_tg=int(tg['seed'][i]),
        succ_tr=int(tr['success'][i]), succ_tg=int(tg['success'][i]),
        ret_tr=round(float(tr['episode_return'][i]), 1), ret_tg=round(float(tg['episode_return'][i]), 1),
        first_lift_tr=int(np.argmax(tr['is_success'][i])) if tr['is_success'][i].any() else -1,
        first_lift_tg=int(np.argmax(tg['is_success'][i])) if tg['is_success'][i].any() else -1,
        lifted_steps_tr=int(tr['is_success'][i].sum()), lifted_steps_tg=int(tg['is_success'][i].sum()),
        max_cube_z_tr=round(float(o_tr[:, 2].max()), 3), max_cube_z_tg=round(float(o_tg[:, 2].max()), 3),
        min_dist_tr=round(float(np.linalg.norm(o_tr[:, 7:10], axis=1).min()), 3),
        min_dist_tg=round(float(np.linalg.norm(o_tg[:, 7:10], axis=1).min()), 3),
        init_obs_diff=round(float(np.abs(o_tr[0] - o_tg[0]).max()), 5),
    ))
df = pd.DataFrame(rows)
print(df.to_string(index=False))

print('\nlabels csv head:')
print(pd.read_csv('/data/rollout_labels.csv').head(8).to_string(index=False))
```