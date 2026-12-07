HYPOTHESIS: unknown

I have not yet looked at any data, so I have no explanation yet. The first step is to load both rollout files, confirm the helper functions and policy weights work, and compare matched episodes (same seed) in training vs target: success rates, episode returns, and phase first-step timings. I will also check the notes file in /work in case this is a restarted session. The outcome I look for is a systematic difference in phase timing or in some observation channel between the two environments that would point to the physical change.

```python
import numpy as np, os, json
print(os.listdir('/work'))
if os.path.exists('/work/notes.md'):
    print(open('/work/notes.md').read())
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(tr.files)
print(tr['obs'].shape, tg['obs'].shape)
print('phase names', tg['phase_names'])
print('train success rate', tr['success'].mean(), 'return', tr['episode_return'].mean())
print('target success', tg['success'], tg['seed'])
print('target returns', np.round(tg['episode_return'],1))
import pandas as pd
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab[lab.file.str.contains('target')].to_string())
print(lab[lab.file.str.contains('train')].head(40).to_string())
```