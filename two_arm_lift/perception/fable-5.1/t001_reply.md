HYPOTHESIS: unknown

I have no results yet. First I will check whether /work/notes.md exists from an earlier session, then load the training and target rollouts, compare matched episodes (same seeds), and look at which phases fail in the target environment and how the observations (pot pose, joint positions, gripper state) diverge over time between training and target for the same initial state. This should reveal whether the target differs in object dynamics (e.g. pot mass/friction), in the arms (joint offsets, controller gains), or in observation layout. A clear, systematic divergence pattern across all 20 matched episodes would confirm an environmental change and point to the cause.

```python
import os, numpy as np, pandas as pd
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'no notes')
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
print(tr['obs'].shape, tg['obs'].shape)
print('phase names', tg['phase_names'])
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab[lab.file.str.contains('target')].to_string())
print('train success rate', tr['success'].mean(), 'train mean return', tr['episode_return'].mean())
print('target seeds', tg['seed'])
```