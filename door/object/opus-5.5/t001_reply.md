HYPOTHESIS: unknown

No results yet. I'll start by checking whether a /work/notes.md exists from an earlier session, then load the data and look at the basics: success rates and returns in both environments. I'll also compare the first observations of matched episodes (target i vs train i), since they share initial states. Any systematic difference in the initial observations or early dynamics will point to what changed in the target environment.

```python
import os, numpy as np, pandas as pd
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'no notes')
print(os.listdir('/work'), edited())
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print('train success', tr['success'].mean(), 'ret', tr['episode_return'].mean())
print('target success', tg['success'].mean(), 'ret', tg['episode_return'].mean())
print('target seeds', tg['seed'][:20], 'train seeds', tr['seed'][:20])
print(OBS_FIELDS)
O_tr, O_tg = tr['obs'], tg['obs']
d0 = O_tg[:,0,:] - O_tr[:20,0,:]
print('max abs diff in initial obs per field:')
for k,s in OBS_FIELDS.items():
    print(k, np.abs(d0[:,s]).max().round(5))
```