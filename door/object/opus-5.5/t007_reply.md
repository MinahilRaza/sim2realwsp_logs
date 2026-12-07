HYPOTHESIS: The target handle has a stronger return torque (spring/stiffness, possibly more damping or friction). The policy's grip-and-press motion turns it more slowly and slips off before full turn, and once released the handle snaps back so the latch re-engages.

Geometry is unchanged: handle_pos relative to the door is the same function of handle and hinge angle in both environments, to within 0.5 mm. When the gripper is away from the handle in the target (d > 7 cm, handle > 0.2 rad), the handle returns toward 0 at −0.044 rad/step (~0.9 rad/s, against gravity since turning moves the tip down). Training rollouts never release the handle under those conditions, so I can't yet compare. I'll relax the condition in training (d > 3–4 cm and handle > 0.2) and look at the failed training episodes 9 and 11. That tells me whether the training handle also springs back, and how fast. If the training handle stays put or returns much more slowly, a stronger handle spring in the target is confirmed.

```python
for name,O in [('tr',O_tr),('tg',O_tg)]:
    d = np.linalg.norm(O[...,10:13],axis=-1)
    dhq = np.diff(O[...,13],axis=1)
    for thr in [0.03,0.04,0.05,0.06]:
        m = (d[:,:-1]>thr)&(O[:,:-1,13]>0.2)&(O[:,:-1,13]<1.5)
        print(name,'d>',thr,'n',m.sum(),'eps',len(np.unique(np.where(m)[0])),'mean dhq',dhq[m].mean().round(4) if m.sum() else None, 'frac neg<-0.01', (dhq[m]<-0.01).mean().round(2) if m.sum() else None)
for e in [9,11]:
    print('train ep',e,[ (t, round(O_tr[e,t,13],3), round(O_tr[e,t,6],3), round(float(np.linalg.norm(O_tr[e,t,10:13])),3), round(O_tr[e,t,60],3)) for t in range(40,500,30)])
```