HYPOTHESIS: unknown

Nothing has been run yet, so I have no evidence about the target environment. I will start by loading both rollout files and comparing headline numbers: success rates, episode returns, and the final hinge and handle angles for the matched episodes 0-19. This shows at which phase the target episodes break down (reaching, turning the handle, or pulling the door). I will also print the observation field layout and the normalisation constants so later analysis uses the right slices. A clear phase where the target episodes diverge from their matched training episodes would give me a first hypothesis.

```python
import numpy as np, pandas as pd
np.set_printoptions(precision=3, suppress=True, linewidth=160)

tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print('train keys', {k: tr[k].shape for k in tr.files})
print('target keys', {k: tg[k].shape for k in tg.files})
print('OBS_FIELDS', OBS_FIELDS)
print('NORM keys', {k: np.shape(v) for k, v in NORM.items()})

print('train success rate', tr['success'].mean(), ' target success rate', tg['success'].mean())
print('train return mean', tr['episode_return'].mean(), ' target return mean', tg['episode_return'].mean())

rows = []
for i in range(20):
    rows.append(dict(ep=i,
        tr_succ=int(tr['success'][i]), tg_succ=int(tg['success'][i]),
        tr_ret=float(tr['episode_return'][i]), tg_ret=float(tg['episode_return'][i]),
        tr_hinge_end=float(tr['obs'][i, -1, 6]), tg_hinge_end=float(tg['obs'][i, -1, 6]),
        tr_hinge_max=float(tr['obs'][i, :, 6].max()), tg_hinge_max=float(tg['obs'][i, :, 6].max()),
        tr_handle_max=float(np.abs(tr['obs'][i, :, 13]).max()), tg_handle_max=float(np.abs(tg['obs'][i, :, 13]).max()),
        tr_dmin=float(np.linalg.norm(tr['obs'][i, :, 10:13], axis=1).min()),
        tg_dmin=float(np.linalg.norm(tg['obs'][i, :, 10:13], axis=1).min())))
df = pd.DataFrame(rows)
print(df.round(3).to_string(index=False))
print(pd.read_csv('/data/rollout_labels.csv').head())
```