HYPOTHESIS: unknown

Nothing has been run yet, so I have no evidence about what differs in the target environment. I will start by loading both rollout files and comparing the basics: success rates, episode returns, and how far the door and handle get in matched episodes (target episode i shares its initial state with training episode i). This first look should show whether the target failures happen during the reach, the handle turn, or the door pull, which narrows down what kind of change to look for. I will also check the first observations of matched episodes to confirm the initial states really match, and print the observation field layout so later analysis uses the right slices.

```python
import numpy as np, pandas as pd
np.set_printoptions(precision=3, suppress=True, linewidth=200)

tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print('train keys', {k: tr[k].shape for k in tr.files})
print('target keys', {k: tg[k].shape for k in tg.files})
print('OBS_FIELDS', OBS_FIELDS)
print('NAMES', NAMES, 'SHAPES', SHAPES)
print('NORM keys', {k: np.shape(v) for k, v in NORM.items()})

To, Ta, Tr = tr['obs'], tr['actions'], tr['rewards']
Go, Ga, Gr = tg['obs'], tg['actions'], tg['rewards']
print('\ntrain success rate', tr['success'].mean(), ' mean return', tr['episode_return'].mean())
print('target success rate', tg['success'].mean(), ' mean return', tg['episode_return'].mean())

rows = []
for i in range(20):
    rows.append(dict(ep=i,
        tr_succ=int(tr['success'][i]), tg_succ=int(tg['success'][i]),
        tr_ret=tr['episode_return'][i], tg_ret=tg['episode_return'][i],
        tr_hinge_max=To[i,:,6].max(), tg_hinge_max=Go[i,:,6].max(),
        tr_hinge_end=To[i,-1,6], tg_hinge_end=Go[i,-1,6],
        tr_handle_max=np.abs(To[i,:,13]).max(), tg_handle_max=np.abs(Go[i,:,13]).max(),
        tr_dmin=np.linalg.norm(To[i,:,10:13],axis=1).min(), tg_dmin=np.linalg.norm(Go[i,:,10:13],axis=1).min(),
        init_diff=np.abs(To[i,0]-Go[i,0]).max()))
df = pd.DataFrame(rows)
print(df.round(3).to_string(index=False))
```