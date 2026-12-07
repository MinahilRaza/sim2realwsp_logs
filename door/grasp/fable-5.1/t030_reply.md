HYPOTHESIS: the target gripper is too weak to push the hand away from the door face: the door-side finger (finger 1) must open into the gap between the handle shaft and the door, and the training policy approaches so close to the door that the strong finger normally shoves the whole compliant arm ~1 cm away while opening; with a weak finger the hand stays put, finger 1 jams at ~0.023 and the grasp wedges

The geometry now fits: the gripper's finger axis is the door-normal direction (world y), finger 1 is on the door side, and in the training twin of ep 5 the hand recedes from the door by 0.9 cm exactly while finger 1 opens from 0.023 to 0.038, whereas in the target the hand stays and finger 1 stops at 0.023. If this is right, the wedge depends on the hand's standoff from the door face when the fingers open, which varies with the random door yaw (the lever direction tilts with the door). I will compute each episode's door yaw from handle_pos − door_pos, the hand's door-normal standoff at the moment finger 1 passes 0.015, and relate these to blocking (q0max) in the target and to the hand's recession during opening in training.

```python
def door_frame(o,t=0):
    dvec=o[t,3:6]-o[t,0:3]  # handle relative to door body (world)
    yaw=np.arctan2(dvec[1],dvec[0])  # direction of lever/door width axis in xy
    return dvec,yaw
rows=[]
for e in range(20):
    o2=tg['obs'][e]; o1=tr['obs'][e]
    dvec,yaw=door_frame(o2)
    # door-face normal: perpendicular to lever direction in xy pointing toward robot (+y-ish)
    lever=np.array([np.cos(yaw),np.sin(yaw),0]); n=np.array([-np.sin(yaw),np.cos(yaw),0]); 
    if n[1]<0: n=-n
    q0=o2[:,60]; t15=np.argmax((q0>0.015)&(np.arange(500)>25))
    standoff_tg=-(o2[t15,10:13]@n)   # eef minus handle along normal (positive = eef farther from door than handle)
    q0t=o1[:,60]; t15b=np.argmax((q0t>0.015)&(np.arange(500)>25)); t35=np.argmax((q0t>0.035)&(np.arange(500)>25))
    standoff_tr=-(o1[t15b,10:13]@n); recede_tr=-((o1[t35,10:13]-o1[t15b,10:13])@n)
    rows.append(dict(ep=e,yaw_deg=np.degrees(yaw)-np.degrees(yaw).round(-2) if False else np.degrees(yaw), standoff_tg=standoff_tg, standoff_tr=standoff_tr, recede_tr=recede_tr, q0max_tg=S_tg[e,5], succ_tg=int(tg['success'][e]), hinge_handle_dist=np.linalg.norm(dvec[:2])))
df=pd.DataFrame(rows); print(df.round(3).to_string())
```