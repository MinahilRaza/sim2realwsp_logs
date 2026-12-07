HYPOTHESIS: the network reads joint velocity as part of its closing decision, and the target's different velocity pattern (descent joints 1 and 3 move about 30% slower, because of the softer arm and the delay) pushes a7 positive about 1 cm too early. That is why the grasp lands higher.

Triggers: target closes at mean dist 0.031 (eef z 0.846) versus 0.022 (eef z 0.837) in matched training episodes, and swapping only the joint_vel group to the matched train state lowers a7 by 0.215 on average. Next I'll determine which joint velocities matter and in which direction (per-joint swaps, plus scaling the descent joints' velocity).

```python
pairs=[]
for e in range(20):
    t2=int(R[e,2]); d2=np.linalg.norm(O_tg[e,t2,7:10])
    dd=np.linalg.norm(O_tr[e,:150,7:10],axis=1); cand=np.where(O_tr[e,:150,56]>0.0385)[0]
    t1=cand[np.argmin(np.abs(dd[cand]-d2))]; pairs.append((e,t1,t2))
OT=np.array([O_tg[e,t2] for e,t1,t2 in pairs]); OR=np.array([O_tr[e,t1] for e,t1,t2 in pairs])
bt=act(Wd,OT)[:,7]
print("qd target (mean) ",OT[:,31:38].mean(0).round(3)); print("qd train matched ",OR[:,31:38].mean(0).round(3))
print("acc target       ",OT[:,38:45].mean(0).round(3)); print("acc train matched",OR[:,38:45].mean(0).round(3))
print("\nper-joint velocity swap -> d a7 (mean):")
for j in range(7):
    o2=OT.copy(); o2[:,31+j]=OR[:,31+j]; print(" joint",j,(act(Wd,o2)[:,7]-bt).mean().round(3))
for nm,idx,f in (("j1,j3 qd x1.4",[32,34],1.4),("j1,j3 qd x2",[32,34],2.0),("j1,j3 qd x0.7",[32,34],0.7)):
    o2=OT.copy(); o2[:,idx]*=f; print(nm,(act(Wd,o2)[:,7]-bt).mean().round(3))
# policy a7 as function of qd1 (descent joint velocity), holding the rest at target trigger states
for v in (0.05,0.08,0.11,0.15,0.2):
    o2=OT.copy(); o2[:,32]=v; o2[:,34]=v*0.96; print(" qd1=qd3 set to",v,"-> mean a7 %.3f"%act(Wd,o2)[:,7].mean())
print("a7 base",bt.mean().round(3))
```