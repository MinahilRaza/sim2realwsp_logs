HYPOTHESIS: the target pot body is scaled ~1.2 (rim/handles 2.8 cm higher, walls 1.4 cm further out); the policy's descent is open-loop (fixed ~2 mm/step schedule tied to the joint configuration) while only its lateral motion servoes the handle, so with the raised rim the fingertips reach rim level ~14 steps earlier than in training, before the lateral servo has moved the gripper over the bar, and the arm wedges on the rim/handle loop.

The sensitivity ranking confirms the descent is driven by joint-configuration channels (elbow angle q4, q2) and by the lateral g2h components, not by g2h_z, so I cannot fix the arc through the handle-height input. Before choosing between "faster lateral servo" (scale the g2h-xy input columns) and "later/slower descent", I want to know which initial conditions succeed in the target: I will tabulate pot yaw, initial handle-frame offsets, the inward offset at which the gripper crosses +25 mm height, and the stall, for successes vs failures. If successes are those where the lateral offset is already small when the gripper reaches rim height, then increasing the lateral servo speed (so that lateral convergence precedes the descent) is the right lever and I can quantify the required gain (lateral distance to cover within the ~10-20 steps the descent takes).

```python
def first_cross(R, h=0.025):
    tt=np.where(R[:,2]<h)[0]; return (tt[0], R[tt[0]]) if len(tt) else (None,None)
print('TARGET: seed succ yaw(deg) | robot0: rel0, cross25 (t, inward, along), grasp_first | robot1 same')
for k in range(20):
    yaw = np.degrees(yaw_of_quat(O_tg[k,0,3:7]))
    row=f'seed {seeds_tg[k]:2d} succ {int(tg["success"][k])} yaw {yaw:+6.1f} |'
    for r in (0,1):
        R=rel_traj(O_tg,k,r); t,c=first_cross(R)
        row+=f' r{r} rel0 {np.round(R[0]*1000,0)} cross25 t={t} ({np.round(c[:2]*1000,0) if c is not None else None}) grasp {tg["phase_first_step"][k,2+r]:4d} |'
    print(row)
print('\nTRAIN (first 25): same')
for e in range(25):
    yaw = np.degrees(yaw_of_quat(O_tr[e,0,3:7]))
    row=f'ep {e:2d} succ {int(tr["success"][e])} yaw {yaw:+6.1f} |'
    for r in (0,1):
        R=rel_traj(O_tr,e,r); t,c=first_cross(R)
        row+=f' r{r} rel0 {np.round(R[0]*1000,0)} cross25 t={t} ({np.round(c[:2]*1000,0) if c is not None else None}) grasp {tr["phase_first_step"][e,2+r]:4d} |'
    print(row)
```