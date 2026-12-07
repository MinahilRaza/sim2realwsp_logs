HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) and about 2 steps of action latency. The weaker servo gives the policy too little static torque and the latency makes its fast feedback oscillate, so in about half of the episodes it cannot finish turning the handle and pull the door.

The last run compared saturation fractions per joint and task phase. In failing target episodes, joints 2 and 3 are saturated 79–90% of the time during the turn, so a plain output gain cannot add force there. The kernel may not hold my earlier variables after the restart, so I will reload the data. First I will set up a per-episode timeline to pin down the failure mechanism before choosing between fix families. The timeline covers: when the handle passes 0.5/1.0/1.2 rad, when the hinge starts moving, when and how much the gripper closes, and where the end effector sits relative to the handle at those times. If the successful episodes all close the gripper or pass a handle threshold (about 1.2 rad) that the failing ones never reach, the failure is a force deficit in the turn phase. That would point to restoring the policy's effective action strength, not to the oscillation alone.

```python
import numpy as np, pandas as pd
tr = np.load('/data/train_rollouts.npz'); tg = np.load('/data/target_rollouts.npz')
O_tr, A_tr, S_tr = tr['obs'], tr['actions'], tr['success']
O_tg, A_tg, S_tg = tg['obs'], tg['actions'], tg['success']
def first(c):
    w = np.where(c)[0]; return int(w[0]) if len(w) else -1
def summ(O, A, S, idx, tag):
    rows = []
    for e in idx:
        hq = O[e,:,13]; hg = O[e,:,6]; g = A[e,:,7]; h2e = O[e,:,10:13]
        t12 = first(hq>1.2); tmax = int(np.argmax(hq))
        rows.append(dict(env=tag, ep=e, S=int(S[e]), t05=first(hq>0.5), t10=first(hq>1.0), t12=t12,
            hqmax=round(hq.max(),2), hq_end=round(hq[-1],2), th05=first(hg>0.05), th3=first(hg>0.3), hg_end=round(hg[-1],2),
            tgrip=first(g>0), gfrac=round((g>0).mean(),2), gq_min=round(O[e,:,60].min(),3),
            dz_at_max=round(h2e[tmax,2],3), dx_at_max=round(h2e[tmax,0],3), dy_at_max=round(h2e[tmax,1],3)))
    return rows
df = pd.DataFrame(summ(O_tr,A_tr,S_tr,range(20),'tr') + summ(O_tg,A_tg,S_tg,range(20),'tg'))
pd.set_option('display.width', 250)
print(df.to_string(index=False))
# where does door start to open relative to handle angle (train, all success)
hq_at_open = [O_tr[e, first(O_tr[e,:,6]>0.05), 13] for e in range(100) if first(O_tr[e,:,6]>0.05)>=0]
print('train: handle angle when hinge first >0.05: pct', np.round(np.percentile(hq_at_open,[0,10,50,90,100]),2))
hq_at_open_tg = [O_tg[e, first(O_tg[e,:,6]>0.05), 13] for e in range(20) if first(O_tg[e,:,6]>0.05)>=0]
print('target:', np.round(np.percentile(hq_at_open_tg,[0,10,50,90,100]),2))
```