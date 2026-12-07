HYPOTHESIS: unknown

Nothing has been run yet, so I have no evidence about what differs in the target environment. I will start by loading both rollout files and the label table, then compare matched seeds (same initial state) between training and target: which phases are reached, when, and with what returns. This first pass should show at which phase the target failures break off (reach, grasp, lift, carry, place or back_off), which narrows the kind of environment change to look for. I will also check that the recorded actions are reproduced by the policy forward pass on the recorded observations, so later counterfactual passes can be trusted.

```python
import numpy as np, pandas as pd
np.set_printoptions(precision=4, suppress=True, linewidth=200)

tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print('train keys:', list(tr.keys()))
for k in tr.keys():
    print(' ', k, tr[k].shape, tr[k].dtype)
print('target shapes:', {k: tg[k].shape for k in tg.keys()})
print('phase_names:', list(tr['phase_names']))
print('OBS_FIELDS:', OBS_FIELDS)
print('NAMES:', NAMES, 'SHAPES:', SHAPES)
print('NORM keys:', {k: (np.shape(v)) for k, v in NORM.items()} if isinstance(NORM, dict) else type(NORM))

lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.head())
print(lab.columns.tolist())

# sanity check: does the forward pass reproduce the recorded actions?
W = {n: load_original(n) for n in NAMES}
for name, d in [('train', tr), ('target', tg)]:
    obs = d['obs'].reshape(-1, 64)
    act = policy_act(W, obs)
    err = np.abs(act - d['actions'].reshape(-1, 8))
    print(name, 'max action reproduction error:', err.max(), 'mean:', err.mean())

# matched-seed comparison
seeds_t = tg['seed']
pn = list(tr['phase_names'])
rows = []
for j, s in enumerate(seeds_t):
    i = int(np.where(tr['seed'] == s)[0][0])
    rows.append(dict(seed=int(s),
                     tr_succ=bool(tr['success'][i]), tg_succ=bool(tg['success'][j]),
                     tr_ret=round(float(tr['episode_return'][i]), 1), tg_ret=round(float(tg['episode_return'][j]), 1),
                     **{f'tr_{p}': int(tr['phase_first_step'][i][k]) for k, p in enumerate(pn)},
                     **{f'tg_{p}': int(tg['phase_first_step'][j][k]) for k, p in enumerate(pn)}))
cmp = pd.DataFrame(rows)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(cmp.to_string())
print('train success rate:', tr['success'].mean())
```