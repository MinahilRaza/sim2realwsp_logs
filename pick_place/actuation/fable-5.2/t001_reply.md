HYPOTHESIS: unknown

I have not looked at any data yet, so I have no explanation for the target failures. First I will load both rollout files and the label table, then compare success rates, returns and the first step of each phase between the training rollouts and the 20 target rollouts (matched by initial state). This should show at which phase the target episodes break down (reach, grasp, lift, carry, place or back_off), which narrows where to look in the observations and actions. A clear drop at one phase would give a first hypothesis; if every phase is reached equally often, I will look at the timing and the final states instead.

```python
import numpy as np, pandas as pd

tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print('train keys:', list(tr.keys()))
for k in tr.keys():
    print(k, tr[k].shape, tr[k].dtype)
print()
for k in tg.keys():
    print(k, tg[k].shape, tg[k].dtype)

phase_names = [str(p) for p in tr['phase_names']]
print('\nphases:', phase_names)
print('train success rate:', tr['success'].mean(), ' target success rate:', tg['success'].mean())
print('train return mean:', tr['episode_return'].mean(), ' target return mean:', tg['episode_return'].mean())

def phase_summary(d, name, idx=None):
    pfs = d['phase_first_step']
    if idx is not None:
        pfs = pfs[idx]
    print(f'\n{name}: share reached / median first step')
    for j, p in enumerate(phase_names):
        col = pfs[:, j]
        reached = col >= 0
        med = np.median(col[reached]) if reached.any() else float('nan')
        print(f'  {p:9s} {reached.mean():.2f}  median {med}')

phase_summary(tr, 'TRAIN all 100')
phase_summary(tr, 'TRAIN first 20 (matched)', idx=np.arange(20))
phase_summary(tg, 'TARGET 20')

print('\nmatched episodes: train success vs target success, returns, phase first steps')
rows = []
for i in range(20):
    rows.append(dict(ep=i, tr_succ=int(tr['success'][i]), tg_succ=int(tg['success'][i]),
                     tr_ret=round(float(tr['episode_return'][i]), 1), tg_ret=round(float(tg['episode_return'][i]), 1),
                     tr_ph=list(tr['phase_first_step'][i]), tg_ph=list(tg['phase_first_step'][i])))
pd.set_option('display.width', 250)
print(pd.DataFrame(rows).to_string(index=False))

print('\nOBS_FIELDS:', OBS_FIELDS)
print('NAMES:', NAMES, 'SHAPES:', SHAPES)
```