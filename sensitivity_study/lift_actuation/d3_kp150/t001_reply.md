HYPOTHESIS: unknown

No results have come back yet, so I start by looking at the data. I will check the file contents, the stored policy's reproducibility (does policy_act on recorded observations give the recorded actions?), and the notes file in case this is a restart. I will then compare the 20 target episodes with the training episodes of the same seed at step 0 and over time. Where observations differ at step 0 would point to a sensing or initial-condition change. Where they match at step 0 but diverge under the same action would point to a dynamics or actuation change.

```python
import numpy as np, os, pandas as pd
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print(os.listdir('/data'), os.listdir('/work'))
if os.path.exists('/work/notes.md'): print(open('/work/notes.md').read())
tr=dict(np.load('/data/train_rollouts.npz',allow_pickle=True)); te=dict(np.load('/data/target_rollouts.npz',allow_pickle=True))
for k,v in tr.items(): print('train',k,v.shape,v.dtype)
for k,v in te.items(): print('target',k,v.shape,v.dtype)
print(OBS_FIELDS)
print({k:(v if np.ndim(v)==0 else np.shape(v)) for k,v in NORM.items()})
W=current_weights()
for d,n in ((tr,'train'),(te,'target')):
    a=np.array([policy_act(W,d['obs'][i]) for i in range(len(d['obs']))])
    print(n,'max |policy_act - recorded|',np.abs(a-d['actions']).max())
print('train success',tr['success'].mean(), 'seeds',tr['seed'][:5])
print('target seeds',te['seed']); print('target success',te['success'].astype(int)); print('return',te['episode_return'])
print('matched train success',tr['success'][te['seed']].astype(int)); print(tr['episode_return'][te['seed']])
# initial obs comparison
d0=te['obs'][:,0]-tr['obs'][te['seed'],0]
print('step0 diff max abs per field:')
for f,s in OBS_FIELDS.items(): print(f, np.abs(d0[:,s]).max(), 'mean',d0[:,s].mean(0))
```