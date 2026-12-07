HYPOTHESIS: The target cube is physically larger (about +3.5 mm half-size) and heavier (about +0.04 kg). The larger size leaves less lateral finger clearance, so the fingertips land on the cube top in about 20% of episodes (mode A). The extra weight makes the hold sag (mode B).

Edits E1 (cube height calibration) and E2 (gated payload feed-forward) already address the height reading and the hold. Mode A remains: in the four failing episodes the lateral error |g2c y| is still about 14 mm when the hand descends, which exceeds the reduced clearance. Next I will measure how strongly the policy corrects y during the approach and when it starts to descend. Then I will test, with counterfactual forward passes, whether making it read lateral error with more sensitivity brings the y error down before the descent, without disturbing the gripper or other phases. A y-error reduction at crossing height, with no change in the gripper command, would support this fix. Large side effects on a_grip, or no y change, would refute it.

```python
import numpy as np, pandas as pd
tr = np.load('/data/train_rollouts.npz'); tg = np.load('/data/target_rollouts.npz')
Otr, Atr, Otg, Atg = tr['obs'], tr['actions'], tg['obs'], tg['actions']
print(Otr.shape, Otg.shape, list(OBS_FIELDS.keys()))
print('target success', tg['success'].astype(int), 'train(0..19)', tr['success'][:20].astype(int))
# eef y velocity per step & g2c y in approach phase
def eef_vel(O): return O[:,1:,45:48]-O[:,:-1,45:48]
for name,O,A in (('train',Otr,Atr),('target',Otg,Atg)):
    v = eef_vel(O)
    gy = O[:,:-1,8]; gx=O[:,:-1,7]; gz=O[:,:-1,9]
    sel = np.zeros(gy.shape,bool); sel[:,5:60]=True
    # restrict to open-gripper approach: a_grip<0
    sel &= (A[:,:-1,7]<0)
    X = np.c_[gy[sel], gx[sel], gz[sel], np.ones(sel.sum())]
    for k,lab in enumerate('xyz'):
        coef,*_ = np.linalg.lstsq(X, v[...,k][sel], rcond=None)
        print(name, 'v'+lab, 'coef on (gy,gx,gz,1):', np.round(coef,4))
```