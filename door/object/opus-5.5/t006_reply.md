HYPOTHESIS: The policy's grip on the handle is less effective in the target (lower friction or a harder-to-move door/handle), so the gripper slips off while turning and pulling. The fingers then close on nothing (gripper_qpos → 0), the handle drops back, and the door stalls below 0.3 rad.

Early handle turning in the target is similar or only slightly slower. But the gripper sits farther from the handle during turning (d ≈ 0.03 vs 0.015 m). The fingers close further (gripper_qpos falls to 0.02 and then 0.000, versus 0.02–0.04 in training, where the handle blocks the fingers). In target ep 0 the handle reached 1.55 rad and the door 0.17 rad. Then the grip was lost (g → 0, d → 0.056), the handle fell back to 1.13 and the door stalled.

Before editing anything I need to pin down which physical parameter changed. I'll check four things. (1) Is the handle geometry unchanged: does handle_pos relative to door_pos follow the same function of handle angle and hinge angle? (2) Does the handle sag or fall back the same way without contact? (3) How does the hinge behave when released? (4) Where does the eef sit relative to the handle, in the door frame, during turning? A changed geometry would show in check 1. Changed handle or hinge joint dynamics would show in checks 2–3 when the arm is away.

```python
# geometry: handle_pos - door_pos vs (hq, hinge) ; compare via nearest neighbours
def rel(O): return (O[...,3:6]-O[...,0:3])
from sklearn.neighbors import KNeighborsRegressor
Xtr = np.stack([O_tr[...,13].ravel(), O_tr[...,6].ravel()],1)
# need door rotation too: approximate via door_pos? door yaw unknown; use per-episode matched pairs instead
for e in [0,3]:
    R_tr = rel(O_tr[e]); R_tg = rel(O_tg[e])
    # pick times with similar hq and hinge
    for t in [100,130,150]:
        j = np.argmin(np.abs(O_tr[e,:,13]-O_tg[e,t,13]) + np.abs(O_tr[e,:,6]-O_tg[e,t,6])*3)
        print(e,t,'tg hq %.3f hg %.3f rel'%(O_tg[e,t,13],O_tg[e,t,6]), R_tg[t].round(4), '| tr t',j,'hq %.3f hg %.3f'%(O_tr[e,j,13],O_tr[e,j,6]), R_tr[j].round(4))
# handle free drift when eef far (d>0.06) and hq>0.1
for name,O in [('tr',O_tr),('tg',O_tg)]:
    d = np.linalg.norm(O[...,10:13],axis=-1)
    dhq = np.diff(O[...,13],axis=1); dhg = np.diff(O[...,6],axis=1)
    m = (d[:,:-1]>0.07)&(O[:,:-1,13]>0.2)
    m2 = (d[:,:-1]>0.07)&(O[:,:-1,6]>0.05)
    print(name,'far&hq>0.2 n',m.sum(),'mean dhq/step',dhq[m].mean().round(5) if m.sum() else None, ' far&hinge>0.05 n',m2.sum(),'mean dhg',dhg[m2].mean().round(5) if m2.sum() else None)
```