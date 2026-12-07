HYPOTHESIS: unknown

I have not looked at any data yet. First I will load the training and target rollouts, check the notes file in /work (in case this is a restart), and compare matched episodes (same seed) between the two environments: phase timings, success labels, and where the trajectories first diverge in observation space. The outcome I am looking for is which observation fields differ systematically between target and training at matched steps before the actions diverge, which would point to the environmental change (e.g. a shifted/scaled sensor, a changed object, a different dynamics parameter).

```python
import numpy as np, os, pandas as pd
np.set_printoptions(precision=4, suppress=True, linewidth=150)
print(os.path.exists('/work/notes.md'))
if os.path.exists('/work/notes.md'):
    print(open('/work/notes.md').read()[:6000])
print(os.listdir('/work'))
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
print(tr['obs'].shape, tg['obs'].shape)
print('train success rate', tr['success'].mean(), 'target (selected)', tg['success'].mean())
print('target seeds', tg['seed'])
print('phase names', tg['phase_names'])
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab[lab.file.str.contains('target')].to_string())
```