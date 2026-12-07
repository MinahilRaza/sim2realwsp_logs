HYPOTHESIS: unknown

Nothing has been run yet, so I have no evidence about the target environment. I will start by loading both rollout files and comparing matched episodes 0-19: success rates, returns, and how far each episode gets (reach distance, finger contact, cube height). I will also check per-field observation differences at step 0 and over time, to see whether the change shows up in the observations themselves or only in how actions play out. A difference already at step 0 would point to a changed observation or geometry; identical starts with diverging trajectories would point to changed dynamics or actuation.

```python
import numpy as np, pandas as pd
np.set_printoptions(precision=4, suppress=True, linewidth=160)

tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print('train keys:', list(tr.keys()))
for k in tr.keys():
    print(' ', k, tr[k].shape, '| target', tg[k].shape)

print('\nOBS_FIELDS:', OBS_FIELDS)
print('NORM keys:', list(NORM.keys()) if hasattr(NORM, 'keys') else type(NORM))

print('\ntrain success rate: %.2f (n=%d)' % (tr['success'].mean(), len(tr['success'])))
print('train[0:20] success rate: %.2f' % tr['success'][:20].mean())
print('target success rate: %.2f (n=%d)' % (tg['success'].mean(), len(tg['success'])))
print('train return mean %.1f | train[0:20] %.1f | target %.1f' % (
    tr['episode_return'].mean(), tr['episode_return'][:20].mean(), tg['episode_return'].mean()))

# per-episode summary for matched episodes
ot, og = tr['obs'], tg['obs']
rows = []
for i in range(20):
    dt = np.linalg.norm(ot[i, :, 7:10], axis=1)
    dg = np.linalg.norm(og[i, :, 7:10], axis=1)
    rows.append(dict(ep=i, seed_tr=int(tr['seed'][i]), seed_tg=int(tg['seed'][i]),
                     succ_tr=int(tr['success'][i]), succ_tg=int(tg['success'][i]),
                     ret_tr=round(float(tr['episode_return'][i]), 1), ret_tg=round(float(tg['episode_return'][i]), 1),
                     mind_tr=round(float(dt.min()), 4), mind_tg=round(float(dg.min()), 4),
                     maxz_tr=round(float(ot[i, :, 2].max()), 4), maxz_tg=round(float(og[i, :, 2].max()), 4),
                     endz_tr=round(float(ot[i, -1, 2]), 4), endz_tg=round(float(og[i, -1, 2]), 4),
                     lift_steps_tr=int(tr['is_success'][i].sum()), lift_steps_tg=int(tg['is_success'][i].sum())))
df = pd.DataFrame(rows)
print('\n', df.to_string(index=False))

# step-0 observation difference between matched episodes
d0 = np.abs(og[:, 0, :] - ot[:20, 0, :]).max(axis=0)
print('\nmax |obs diff| at step 0, per field:')
for name, sl in OBS_FIELDS.items():
    print('  %-22s %s' % (name, d0[sl]))
```