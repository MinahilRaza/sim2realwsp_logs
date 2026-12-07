HYPOTHESIS: unknown

This is the start of the session, so I have no results yet. First I'll check whether /work/notes.md already exists from an earlier session. Then I'll load both rollout files and compare, for the 20 matched episodes, the success rate and the first step of each phase in the training versus the target environment. That will show where in the task sequence the target episodes fail (reach, grasp, lift, carry or place), which narrows down what in the environment changed.

```python
import os, numpy as np, pandas as pd
print(os.path.exists('/work/notes.md') and open('/work/notes.md').read())
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print({k: tr[k].shape for k in tr.files})
print(tg['phase_names'])
print('train success', tr['success'].mean(), 'first20', tr['success'][:20].mean(), 'target', tg['success'].mean())
pf_tr = tr['phase_first_step'][:20]; pf_tg = tg['phase_first_step']
df = pd.DataFrame({'seed_tr':tr['seed'][:20],'seed_tg':tg['seed'],'succ_tr':tr['success'][:20],'succ_tg':tg['success'],
                   'ret_tr':tr['episode_return'][:20].round(0),'ret_tg':tg['episode_return'].round(0)})
for j,n in enumerate(tg['phase_names']):
    df[n[:5]+'_tr']=pf_tr[:,j]; df[n[:5]+'_tg']=pf_tg[:,j]
print(df.to_string())
print('target phase shares', (pf_tg>=0).mean(0))
print('train phase shares', (tr['phase_first_step']>=0).mean(0))
```