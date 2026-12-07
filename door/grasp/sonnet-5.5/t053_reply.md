HYPOTHESIS: the target's finger 0 (the fast-moving finger 1 behaves normally) opens late or jams, and the policy opens the gripper only marginally before the hand reaches the handle, so a slightly later or weaker finger 0 makes the approach fail; the fix is to make the policy open the gripper earlier (anticipation) and read both fingers.

The saturation table is the cleanest evidence so far. With a fully-open command held for at least 6 steps near the handle, training finger 0 sits at 0.0399 ± 0.0008, but in the target it sits at 0.032 ± 0.008 (episode 5 is stuck at 0.023 for 396 steps). Finger 1 is identical in both (−0.0399). With a fully-closed command around the handle, training holds the handle at (q0, q1) = (0.024, −0.007); the target ends pinned at (0.039, −0.001): finger 1 closes and pushes finger 0 out to its limit. So finger 0 is physically weaker or impeded, and the policy, which mostly reads q1 (sensitivity 0.27 vs 0.03 for q0), cannot see this. In the target, the integrator reaches fully open at nearly the same time the hand arrives (c ≤ −0.99 at t ≈ 42–61), so any finger-0 lag is fatal. Next I need what triggers the policy's open command (a7 going negative at t ≈ 21–33) to see whether it can be moved earlier. I'll print a7 against distance, hand-to-handle components, and q1 around the trigger in the training episodes (identical to the target for t ≲ 20).

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
# trigger analysis in training rollouts (all 100): time of first a7<0 after t>=15, and obs at that time
O=tr['obs']; A=tr['actions']
rows=[]
for e in range(O.shape[0]):
    m=(A[e,:,7]<0)&(np.arange(500)>=15)
    if not m.any(): continue
    t=int(np.argmax(m)); h2e=O[e,t,F['handle_to_eef_pos']]
    rows.append((t,np.linalg.norm(h2e),*h2e,O[e,t,61],O[e,t,63],A[e,t,7], A[e,t-1,7]))
rows=np.array(rows)
print('trigger time mean/sd',rows[:,0].mean().round(1),rows[:,0].std().round(1),' dist at trigger mean/sd',rows[:,1].mean().round(3),rows[:,1].std().round(3))
print('h2e at trigger mean',rows[:,2:5].mean(0),'sd',rows[:,2:5].std(0))
print('corr(trigger t, dist)',np.corrcoef(rows[:,0],rows[:,1])[0,1].round(3))
# a7 and distance traces for 6 eps, t=14..40
for e in [0,1,2,3,4,5]:
    print('ep',e,'t=14..40  a7:',A[e,14:41:2,7].round(2))
    print('        dist:',np.linalg.norm(O[e,14:41:2,F['handle_to_eef_pos']],axis=1).round(3))
    print('        h2e_y:',O[e,14:41:2,11].round(3), 'h2e_x:',O[e,14:41:2,10].round(3))
# sensitivity of a7 at trigger-time obs to each field group (finite differences), scaled by 1 sd
Xtrig=np.array([O[e,int(np.argmax((A[e,:,7]<0)&(np.arange(500)>=15))),:] for e in range(O.shape[0]) if ((A[e,:,7]<0)&(np.arange(500)>=15)).any()])
base=policy_act(W0,Xtrig)[:,7]
sd_=np.sqrt(NORM['obs_var'])
print('base a7 at trigger obs: mean',base.mean().round(3),'sd',base.std().round(3))
for name,sl in F.items():
    idx=range(sl.start,sl.stop); eff=[]
    for i in idx:
        Xp=Xtrig.copy(); Xp[:,i]+=sd_[i]*0.5; eff.append((policy_act(W0,Xp)[:,7]-base).mean())
    print('%-18s mean d a7 for +0.5sd each dim:'%name, np.round(eff,3))
```