HYPOTHESIS: The target handle is not impossibly stiff: under train-like push strength it turns at 0.009-0.010 rad/step, close to the training rate. The policy fails because it settles into a weak-push standoff with the eef about 4.5 cm from the handle (strength 0.07-0.27 versus 0.63-0.72 in the three successes and in episodes 0 and 7, which got the handle to about 1.5 rad).

The per-episode table is clear-cut. In all 17 failures that never got the handle to about 1.5 rad, the push strength in the 0.2-0.9 rad window is 0.07-0.27 and the eef is 4.0-4.8 cm from the handle. In the successes and the two near-misses it is 0.63-0.72 at 2.4-3.0 cm. The handle rate under strong push is similar in both environments, so the problem is not mainly a stiffer handle but a policy that under-pushes in the target's contact geometry. Two things are still open: whether strong pushes keep turning the handle at the high angles (0.7-1.1 rad) where the target stalls, and why episodes 0 and 7 turned the handle fully but the door only reached hinge 0.17-0.28. So I'll look at handle rate versus angle for strong pushes in both environments, and at the hinge/pull phase in those four episodes.

```python
import numpy as np, pandas as pd
np.set_printoptions(linewidth=200, suppress=True, precision=3)
# (1) handle rate vs angle for strong pushes (S>0.5) and weak pushes (S<0.35)
def rate_by_angle(S, O, tag):
    q=np.abs(O[...,13]); dq=np.zeros_like(q); dq[:,:-1]=q[:,1:]-q[:,:-1]
    ok=(O[...,6]<0.02); ok[:,-1]=False
    edges=[0.1,0.3,0.5,0.7,0.9,1.1,1.3,1.7]
    for lab,cond in [('strong S>0.5',S>0.5),('weak S<0.35',S<0.35)]:
        row=[]
        for lo,hi in zip(edges[:-1],edges[1:]):
            k=ok&cond&(q>=lo)&(q<hi)
            row.append(f'{int(k.sum())}:{dq[k].mean():.4f}' if k.sum()>3 else f'{int(k.sum())}:  -  ')
        print(tag,lab,'  '.join(row))
print('angle bins', [0.1,0.3,0.5,0.7,0.9,1.1,1.3,1.7])
rate_by_angle(S_tg,O_tg,'TG'); rate_by_angle(S_tr,O_tr,'TR')
# (2) hinge timeline for eps 0,7 (near misses) and 1,19 (successes), every 20 steps from handle turn
for e in [0,7,1,19]:
    q=np.abs(O_tg[e,:,13]); hg=O_tg[e,:,6]
    tt=np.arange(0,500,25)
    print(f'TG ep{e} succ={int(tg["success"][e])} t:', tt[:20])
    print('   |hq|', q[tt].round(2)); print('   hinge', hg[tt].round(3)); print('   dist ', np.linalg.norm(O_tg[e,tt,10:13],axis=-1).round(3)); print('   grip ', A_tg[e,tt,7].round(2))
# (3) pull phase: hinge rate vs action in TG and TR when handle>1.2 and hinge in (0.0,0.3)
mp_tr=(np.abs(O_tr[...,13])>1.2)&(O_tr[...,6]>0.0)&(O_tr[...,6]<0.3)
mp_tg=(np.abs(O_tg[...,13])>1.2)&(O_tg[...,6]>0.0)&(O_tg[...,6]<0.3)
print('pull steps TR',mp_tr.sum(),'TG',mp_tg.sum())
print('TR pull mean a', np.clip(A_tr[mp_tr][:,:7],-1,1).mean(0)); print('TG pull mean a', np.clip(A_tg[mp_tg][:,:7],-1,1).mean(0))
hrate=lambda O: np.concatenate([O[:,1:,6]-O[:,:-1,6], np.zeros((O.shape[0],1))],1)
print('hinge rate TR', hrate(O_tr)[mp_tr].mean().round(4), ' TG', hrate(O_tg)[mp_tg].mean().round(4))
```