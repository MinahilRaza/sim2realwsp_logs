HYPOTHESIS: the target pot body is scaled ~1.2 (rim/handles 2.8 cm higher, walls 1.4 cm further out); the policy's learned approach arc (inward-and-down, then outward to the bar) reaches rim height while the gripper is still ~4 cm inside the bar, so the inner finger jams against the raised wall/rim and the weak impedance controller (≤2.5 Nm per joint) cannot free it, even though the policy keeps commanding outward-and-down motion.

In the stuck phase the policy commands 20-60 mm/step outward and 15-45 mm/step downward in the handle frame, yet the gripper moves <1 mm/step — the arm is wedged, with one finger joint pressed in by 0.9 cm. In training, at the height of 2.5 cm above the bar the gripper is only ~1.5-2 cm inward (inner finger ~3 cm clear of the wall); in target it is ~4 cm inward at the same height (finger at the wall). To make the fix robust I need the approach corridor over all episodes: for every target episode and both robots I will find the stall point (intended motion large, achieved motion tiny) in the handle frame, and for the successful training approaches the inward offset at which the gripper crosses rim height. This tells me how much earlier the outward motion must happen (or how much higher the arc), which fixes the size of the edit.

```python
def eef_speed(O, e, robot):
    sl = F['robot0_eef_pos'] if robot==0 else F['robot1_eef_pos']
    return np.linalg.norm(np.diff(O[e][:,sl],axis=0),axis=1)
def rel_traj(O, e, robot):
    return np.array([rel_in_handle_frame(O[e,t],robot) for t in range(O.shape[1])])
def stall_point(O, A, e, robot):
    sp = eef_speed(O,e,robot); R = rel_traj(O,e,robot)
    intend = np.array([np.linalg.norm(intended_motion(O[e,t],A[e,t],robot)) for t in range(0,120)])
    # stall: first t in 5..119 with intend>8mm and achieved <1mm for 5 consecutive steps
    for t in range(5,115):
        if np.all(sp[t:t+5]<0.001) and np.all(intend[t:t+5]>0.008): return t, R[t]
    return None, None
print('TARGET stall points (t, inward, along, up in mm), rel at t=0')
for k in range(20):
    for r in (0,1):
        t, R = stall_point(O_tg, A_tg, k, r)
        print(f'seed {seeds_tg[k]:2d} r{r} succ {int(tg["success"][k])} grasp_first {tg["phase_first_step"][k,2+r]:4d} stall', (t, np.round(R*1000,0) if R is not None else None), 'rel0', np.round(rel_traj(O_tg,k,r)[0]*1000,0))
print('TRAIN: inward offset when crossing up=+25mm (first time) for robot0/1, successes only')
cross=[]
for e in range(100):
    if not tr['success'][e]: continue
    for r in (0,1):
        R = rel_traj(O_tr,e,r)
        tt = np.where(R[:,2]<0.025)[0]
        if len(tt): cross.append((r, R[tt[0],0], R[tt[0],1], tt[0]))
cross=np.array(cross)
for r in (0,1):
    c=cross[cross[:,0]==r]; print(f'robot{r}: inward at crossing mean {c[:,1].mean()*1000:.1f} mm, 10/50/90 pct {np.percentile(c[:,1],[10,50,90])*1000}, along pct {np.percentile(c[:,2],[10,50,90])*1000}, t pct {np.percentile(c[:,3],[10,50,90])}')
```