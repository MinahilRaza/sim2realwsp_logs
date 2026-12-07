HYPOTHESIS: unknown

Nothing has been run yet, so I have no evidence about the target environment. I will start by loading both rollout files and the label table, then compare success rates and episode returns between training and target, with the 20 matched episodes side by side. I will also look at coarse per-episode summaries (minimum gripper-to-cube distance, maximum cube height, final gripper opening, when the gripper action goes positive) to see in which phase the target episodes diverge: reach, grasp, or lift/hold. If the divergence is in one phase, that narrows down which physical quantity changed; if the observations already differ at step 0, the change is in what the policy sees and not in the dynamics.

```python
import numpy as np, pandas as pd

tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
labels = pd.read_csv('/data/rollout_labels.csv')

print('keys:', list(tr.keys()))
for name, d in [('train', tr), ('target', tg)]:
    print(name, {k: d[k].shape for k in d.keys()})
print('OBS_FIELDS:', OBS_FIELDS)
print('NAMES:', NAMES, 'SHAPES:', SHAPES)

print('\ntrain success rate: %.2f  mean return: %.1f' % (tr['success'].mean(), tr['episode_return'].mean()))
print('target success rate: %.2f  mean return: %.1f' % (tg['success'].mean(), tg['episode_return'].mean()))

def summary(d, n):
    o, a = d['obs'][:n], d['actions'][:n]
    dist = np.linalg.norm(o[:, :, 7:10], axis=2)
    rows = []
    for e in range(n):
        closed = np.where(a[e, :, 7] > 0)[0]
        lifted = np.where(d['is_success'][e] > 0)[0]
        rows.append(dict(
            ep=e, succ=int(d['success'][e]), ret=round(float(d['episode_return'][e]), 1),
            min_dist=round(float(dist[e].min()), 4), t_min_dist=int(dist[e].argmin()),
            max_cube_z=round(float(o[e, :, 2].max()), 4), final_cube_z=round(float(o[e, -1, 2]), 4),
            first_close=int(closed[0]) if len(closed) else -1,
            first_lift=int(lifted[0]) if len(lifted) else -1,
            n_lift_steps=int(d['is_success'][e].sum()),
            final_grip=round(float(o[e, -1, 56] - o[e, -1, 57]), 4)))
    return pd.DataFrame(rows)

pd.set_option('display.width', 250)
print('\nTRAIN (first 20, matched):')
print(summary(tr, 20).to_string(index=False))
print('\nTARGET:')
print(summary(tg, 20).to_string(index=False))

print('\ninitial obs difference (target - train), matched episodes, max abs per field:')
d0 = np.abs(tg['obs'][:, 0] - tr['obs'][:20, 0])
for k, s in OBS_FIELDS.items():
    print('  %-22s %.5f' % (k, d0[:, s].max()))
```