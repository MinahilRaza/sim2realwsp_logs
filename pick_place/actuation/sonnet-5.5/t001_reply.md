HYPOTHESIS: unknown

I have not looked at the data yet. I will first load the training and target rollouts, then compare phase progress, success rates and the action and observation statistics for matched episodes. If the target runs show a systematic difference (for example in the joint response to actions, in the gripper, or in the carton), that will point to the changed environment. If the two sets look alike except at particular phases, the failure is more likely a policy-side problem in those phases.

```python
import numpy as np, pandas as pd
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
print(tr['obs'].shape, tg['obs'].shape)
print("train success", tr['success'].mean(), "target success", tg['success'].mean())
print("train return", tr['episode_return'].mean(), "target return", tg['episode_return'].mean())
print("train first 20 success", tr['success'][:20].mean(), tr['episode_return'][:20].mean())
names = list(tr['phase_names'])
print(names)
pf_tr = tr['phase_first_step']; pf_tg = tg['phase_first_step']
for i in range(20):
    print(i, 'train', pf_tr[i], tr['success'][i], round(float(tr['episode_return'][i]),1), '| target', pf_tg[i], tg['success'][i], round(float(tg['episode_return'][i]),1))
print(pd.read_csv('/data/rollout_labels.csv').head())
print(OBS_FIELDS)
</parameter>
```

Wait — I need to fix the block formatting; here is the correct single block:

```python
import numpy as np, pandas as pd
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
print(tr['obs'].shape, tg['obs'].shape)
print("train success", tr['success'].mean(), "target success", tg['success'].mean())
print("train return", tr['episode_return'].mean(), "target return", tg['episode_return'].mean())
print("train first 20 success", tr['success'][:20].mean(), tr['episode_return'][:20].mean())
names = list(tr['phase_names'])
print(names)
pf_tr = tr['phase_first_step']; pf_tg = tg['phase_first_step']
for i in range(20):
    print(i, 'train', pf_tr[i], tr['success'][i], round(float(tr['episode_return'][i]),1), '| target', pf_tg[i], tg['success'][i], round(float(tg['episode_return'][i]),1))
print(OBS_FIELDS)
```