HYPOTHESIS: The target pot body is ~1.2× larger (handles 2.8 cm higher, 1.4 cm farther out, rim 2.8 cm higher); the policy's reach aims at absolute pot-relative positions learned for the small pot, so the gripper ends up inboard of and above the real handle (eef overshoots toward the pot body) and the grasp/close never engages.

At closest approach the target residual handle−eef is +24 mm (arm0) / +30 mm (arm1) outward and 5–20 mm down, i.e. the gripper sits over the pot body, inboard of the handle, whereas in training the residual is ≈0 outward. Replacing the handle-related inputs by training-geometry values changes the gripper actions most (|Δa|≈0.26 for a[7]), so the network does read those inputs, but the arm motion only changes by ~0.1, consistent with a reach driven mostly by absolute cues. To see the mechanism, I now print the reach time-series (residual, distance, gripper qpos, close command) for failing and succeeding target episodes and the matched training episodes; I expect the failing target arms to drive past the handle toward the pot centre and/or close the gripper early, and the successes to be seeds where the pot rotation happened to put the handle where the arm goes.

```python
def series(o,a,e,t0,t1,step,which):
    rows=[]
    for t in range(t0,t1,step):
        pot=o[e,t,0:3]; h = o[e,t,7:10] if which==0 else o[e,t,10:13]
        rel = o[e,t,13:16] if which==0 else o[e,t,16:19]
        outv=h-pot; outv[2]=0; outv/=np.linalg.norm(outv); side=np.array([-outv[1],outv[0],0])
        gq = o[e,t,65] if which==0 else o[e,t,115]
        ga = a[e,t,7] if which==0 else a[e,t,15]
        rows.append((t, int(1000*np.linalg.norm(rel)), int(1000*(rel@outv)), int(1000*(rel@side)), int(1000*rel[2]), round(float(gq),3), round(float(ga),2), round(float(h[2]),3)))
    return rows
a_tr=tr['actions']; a_tg=tg['actions']
for s in [0,3,13]:
    i=int(np.where(seeds_tg==s)[0][0]); j=int(np.where(seeds_tr==s)[0][0])
    for which in [0,1]:
        print(f'seed {s} arm {which}  (t, dist, out, side, up [mm], gripper qpos, close cmd, handle z)')
        print('  TARGET:', series(o_tg,a_tg,i,0,80,5,which))
        print('  TRAIN :', series(o_tr,a_tr,j,0,80,5,which))
```