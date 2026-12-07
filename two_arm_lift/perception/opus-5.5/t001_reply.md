HYPOTHESIS: unknown

Nothing has been run yet. I will first load the data and the policy, look at the success and phase statistics of the 20 target rollouts next to the matched training rollouts (same seeds), and check that the recorded actions match the policy's forward pass on the recorded observations. That last check tells me whether the policy is deterministic and the observations are the inputs that were used. If the target failures share one phase (for example grasping works but lift fails), that narrows down which physical difference to look for.

```python
import numpy as np, pandas as pd, os, json
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print(list(tr.keys()))
print({k: tr[k].shape for k in tr.keys()})
print({k: tg[k].shape for k in tg.keys()})
print(tg['phase_names'])
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.head(3))
print(lab[lab.file.str.contains('target')].to_string())
W = current_weights()
# check forward pass reproduces recorded actions
a_pred = policy_act(W, tg['obs'].reshape(-1,119)).reshape(tg['actions'].shape)
print('max |pred-rec| target', np.abs(a_pred - tg['actions']).max())
a_pred_tr = policy_act(W, tr['obs'][:10].reshape(-1,119)).reshape(10,500,16)
print('max |pred-rec| train', np.abs(a_pred_tr - tr['actions'][:10]).max())
print(NORM.keys() if hasattr(NORM,'keys') else NORM)
```