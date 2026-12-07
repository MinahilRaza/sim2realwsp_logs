HYPOTHESIS: The target gripper's fingers are weak and slow (force-limited, about 0.05 m/s). In the target, finger 1 jams on the lever in ordinary approach geometries (handle at local x about -0.013 to -0.034 and local y about 0.032 to 0.041), while in training jams needed extreme ones (x ≤ -0.027 and y ≤ 0.036). I suspect the arm presses the hand toward the door, along the finger-opening axis, while finger 1 opens, which pins the weak finger against the lever.

The pass-time table shows the safety margin has disappeared. In training, jams only happened in the three most extreme approaches: handle still 2.7–3.4 cm short along x and closest laterally (y 0.032–0.036). In the target, five jams occur at configurations that overlap the non-jam ones (x -0.013 to -0.022, y 0.038–0.041). So the target fingers lose the contest even in typical approaches. Physically, finger 1 is pinned when the arm's push toward the lever exceeds what the weak finger can resist. I'll check that by estimating the commanded hand motion in the gripper frame. I'll fit a local Jacobian (a data model, not the policy) from approach-phase steps of the training rollouts, then map the commanded joint offsets 0.05·a into hand-motion directions during jams and during successful openings. A commanded motion toward local +y (into the lever) during jams would support an edit that reduces that push while the gripper opens.

```python
jp=OBS_FIELDS['joint_pos']; ep_=OBS_FIELDS['eef_pos']
# local linear Jacobian model from train approach/grasp phase steps (t 20..120), all episodes
dq = (O[:,21:121,jp]-O[:,20:120,jp]).reshape(-1,7)
de = (O[:,21:121,ep_]-O[:,20:120,ep_]).reshape(-1,3)
Jt,res,rk,sv = np.linalg.lstsq(dq, de, rcond=None)   # de ≈ dq @ Jt
pred = dq@Jt
print('Jacobian model R2 per axis', [round(1-((de[:,k]-pred[:,k])**2).mean()/de[:,k].var(),3) for k in range(3)])
def cmd_local(Ob,Ac,i,t):
    R = Rot.from_quat(Ob[i,t,qs]).as_matrix()
    ew = (0.05*Ac[i,t,:7])@Jt
    return R.T@ew
for nm,Ob,Ac,i,ts in [('target jam ep7',Ot,At,7,range(40,84,6)),('target jam ep5',Ot,At,5,range(50,200,25)),('train hover ep34',O,A,34,range(50,120,15)),
                      ('train success ep0',O,A,0,range(42,64,3)),('target success ep13',Ot,At,13,range(38,60,3))]:
    c = np.array([cmd_local(Ob,Ac,i,t) for t in ts])*1000
    print(f'{nm:22s} cmd local mm:', ' '.join(f'[{v[0]:+.1f},{v[1]:+.1f},{v[2]:+.1f}]' for v in c))
```