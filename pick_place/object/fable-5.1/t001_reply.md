HYPOTHESIS: unknown

I have not looked at the data yet. First I will load the training and target rollouts, check the policy file, and compare the matched episodes (same seeds) step by step: where the trajectories first diverge, which observation fields differ at that point (e.g. carton pose, joint positions, eef position), and at which phase the failed target episodes stall. This should reveal what is physically different in the target environment (for example a changed carton position/mass, a different controller gain, or an offset in some observation). I will also reproduce the recorded actions from the recorded observations with the given policy to confirm the forward pass matches.

```python
import numpy as np, pandas as pd, os
np.set_printoptions(precision=4, suppress=True, linewidth=160)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
print('train obs', tr['obs'].shape, 'target obs', tg['obs'].shape)
print('phase names', tr['phase_names'])
print('OBS_FIELDS', OBS_FIELDS)
print('NAMES', NAMES, SHAPES)
print('NORM keys', {k:(np.shape(v) if hasattr(v,'shape') else v) for k,v in NORM.items()} if isinstance(NORM, dict) else NORM)
labels = pd.read_csv('/data/rollout_labels.csv')
print(labels[labels.file.str.contains('target')].to_string())
# check forward pass reproduces actions
W = current_weights()
out = policy_act(W, tr['obs'][0])
print('max action diff train ep0:', np.abs(out - tr['actions'][0]).max())
out = policy_act(W, tg['obs'][0])
print('max action diff target ep0:', np.abs(out - tg['actions'][0]).max())
print('train success rate', tr['success'].mean(), 'target success (selected)', tg['success'].mean())
print('target seeds', tg['seed'])
```