HYPOTHESIS: unknown

I have not looked at any data yet. First I will check which files exist (including any notes from an earlier session), load the training and target rollouts, and confirm that the policy reproduces the recorded actions in both. I will then compare the observation streams of matched episodes at step 0 and over the first few steps. Differences at step 0 would point to an observation or initial-state change such as a sensor offset or cube size. Differences that only appear after actions would point to a dynamics or actuation change such as gain, friction, damping, delay or payload. If the recorded target actions differ from policy(obs), the action channel or the observation channel is altered.

```python
import os, numpy as np, pandas as pd
for d in ['/data','/work','/work/edited']:
    print(d, os.listdir(d) if os.path.exists(d) else None)
if os.path.exists('/work/notes.md'):
    print(open('/work/notes.md').read())
tr = dict(np.load('/data/train_rollouts.npz', allow_pickle=True))
tg = dict(np.load('/data/target_rollouts.npz', allow_pickle=True))
for k,v in tr.items(): print(k, v.shape, tg[k].shape)
print(OBS_FIELDS)
print('train success', tr['success'].mean(), 'target', tg['success'].mean())
print('target seeds', tg['seed']); print('target succ', tg['success'].astype(int))
W = current_weights()
for nm,d in [('train',tr),('target',tg)]:
    O = d['obs'].reshape(-1,60).astype(np.float64)
    A = np.asarray(policy_act(W,O)).reshape(d['actions'].shape)
    err = np.abs(A-d['actions'])
    print(nm,'action repro max err per dim', err.max((0,1)), 'mean', err.mean((0,1)))
idx = [int(s) for s in tg['seed']]
d0 = tg['obs'][:,0]-tr['obs'][idx,0]
np.set_printoptions(precision=4, suppress=True, linewidth=160)
for f,s in OBS_FIELDS.items():
    print(f, 'mean|d0|', np.abs(d0[:,s]).mean(0), 'max', np.abs(d0[:,s]).max())
```