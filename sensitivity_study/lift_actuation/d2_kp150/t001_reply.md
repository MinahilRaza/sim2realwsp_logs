HYPOTHESIS: unknown

No results have been produced yet. I will start by checking the workspace for notes from an earlier session, then load the training and target rollouts and confirm that the recorded actions equal the policy's forward pass. After that I will compare outcome statistics for the matched episodes. This first look should show whether the difference is in observations, dynamics, actuation or contact. If the recorded actions match the forward pass on the recorded observations, observation noise added after recording is ruled out.

```python
import os, numpy as np, pandas as pd
print(os.listdir('/work'), os.listdir('/data'))
if os.path.exists('/work/notes.md'): print(open('/work/notes.md').read())
print('edited:', edited())
print(OBS_FIELDS)
tr = dict(np.load('/data/train_rollouts.npz', allow_pickle=True))
tg = dict(np.load('/data/target_rollouts.npz', allow_pickle=True))
for k in tr: print(k, tr[k].shape, tg[k].shape)
print('train success', tr['success'].mean(), 'target', tg['success'].mean())
print('target seeds', tg['seed'], tg['success'].astype(int))
print('train same seeds', tr['success'][tg['seed']].astype(int))
W = {n: load_original(n) for n in NAMES}
for n in NAMES: print(n, W[n].shape)
for nm, D in (('train',tr),('target',tg)):
    o = D['obs'].reshape(-1,60).astype(np.float64)
    a = policy_act(W, o)
    d = np.abs(a - D['actions'].reshape(-1,8))
    print(nm, 'max |policy - recorded|', d.max(), 'mean', d.mean())
df = pd.DataFrame(dict(seed=tg['seed'], succ=tg['success'], ret=tg['episode_return'], tr_succ=tr['success'][tg['seed']], tr_ret=tr['episode_return'][tg['seed']]))
df
```