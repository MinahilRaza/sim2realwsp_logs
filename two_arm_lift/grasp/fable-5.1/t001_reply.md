HYPOTHESIS: unknown

I have not looked at any data yet. First I will load the policy and both rollout files, check /work/notes.md for prior findings (in case this is a restarted session), and compare the matched target vs training episodes at the level of labels: phase first-steps, returns, and success. Then I will look for the earliest point at which the observations in the matched episodes diverge, which should indicate which quantity of the environment differs (e.g. pot mass, handle position, friction, controller gains). What I expect to see: the same initial observations, then a divergence in some specific observation channel that points to the changed environment parameter.

```python
import numpy as np, os, pandas as pd
print(os.path.exists('/work/notes.md'))
if os.path.exists('/work/notes.md'):
    print(open('/work/notes.md').read()[:6000])
print(edited())
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
print(tr['obs'].shape, tg['obs'].shape)
print(tr['phase_names'])
labels = pd.read_csv('/data/rollout_labels.csv')
print(labels.head())
print(labels[labels.file.str.contains('target')].to_string())
```