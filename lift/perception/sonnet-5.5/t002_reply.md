HYPOTHESIS: unknown

The target success rate is 16/20, against 19/20 for the matched training episodes. Episodes 0, 10 and 11 fail in the target but not in training, and returns of 150 for 10 and 11 mean the arm never gets going. Episode 8 failed in training and succeeds in the target. I'll check the first-step observations for equality and then compare the dynamics, meaning how joint positions, velocities and gripper state respond to actions, between the two environments. I'll also look at when the failing episodes diverge.

```python
import numpy as np
O_tr, A_tr, R_tr = tr['obs'], tr['actions'], tr['rewards']
O_tg, A_tg, R_tg = tg['obs'], tg['actions'], tg['rewards']
print("step0 obs max abs diff matched:", np.abs(O_tr[:20,0]-O_tg[:,0]).max())
# divergence of obs over time
d = np.abs(O_tr[:20]-O_tg).max(-1)
for e in range(20):
    nz = np.where(d[e]>1e-6)[0]
    print(e, 'first diff step', nz[0] if len(nz) else None, 'target succ', int(tg['success'][e]), 'train succ', int(tr['success'][e]))
# first action diffs
da = np.abs(A_tr[:20]-A_tg).max(-1)
for e in range(20):
    nz = np.where(da[e]>1e-6)[0]
    print(e, 'first act diff', nz[0] if len(nz) else None)
# reward time series for failing episodes
for e in [0,10,11]:
    print(e, 'tg rew every 25:', R_tg[e,::25].round(2))
    print(e, 'tr rew every 25:', R_tr[e,::25].round(2))
```