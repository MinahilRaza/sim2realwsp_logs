HYPOTHESIS: in the target environment robot0's joint controller is underdamped (fitted damping D≈5–10 vs ≈12–17 in training at unchanged stiffness K≈50; robot1 is unchanged), so robot0's arm overshoots and oscillates, which disturbs the pot and breaks robot0's (and consequently robot1's) grasp.

The second-order fit gives, for the two cleanest joints (0 and 4), K≈52→52 and D≈16→8.5 for robot0, while robot1's K and D are unchanged — a halving of robot0's damping (critically damped → damping ratio ≈0.5). Now I want to see how this produces failures: for each target failure I'll trace robot0's distance to its handle, grasp flags, gripper command, pot height and tilt over time, and compare with the matched training episode, to see whether the failure is oscillation around the handle (no stable grasp), the pot being knocked away (robot1 never grasps), or the pot being dropped after a lift. This tells me what the fix must achieve (e.g. damp robot0's motion) and at which phase.

```python
def tilt_deg(quat):  # quat x,y,z,w ; angle between body z axis and world z
    x,y,z,w = quat[...,0],quat[...,1],quat[...,2],quat[...,3]
    zz = 1-2*(x*x+y*y)
    return np.degrees(np.arccos(np.clip(zz,-1,1)))
def summarize(d, i, steps):
    o=d['obs'][i]; a=d['actions'][i]; ph=d['phases'][i]
    d0=np.linalg.norm(o[:,13:16],axis=1); d1=np.linalg.norm(o[:,16:19],axis=1)
    print(f" step  d0    d1    g0 g1 L S  grip0 grip1  potz  tilt  |a0 joints| v0norm")
    for t in steps:
        print(f" {t:4d} {d0[t]:.3f} {d1[t]:.3f}  {int(ph[t,2])}  {int(ph[t,3])} {int(ph[t,4])} {int(ph[t,5])} {a[t,7]:+.2f} {a[t,15]:+.2f} {o[t,2]:.3f} {tilt_deg(o[t,3:7]):5.1f} {np.abs(a[t,:7]).mean():.2f} {np.linalg.norm(o[t,40:47]):.2f}")
steps=[0,5,10,15,20,25,30,35,40,45,50,60,70,80,100,150,200,300,499]
for i in [0,7]:
    print(f"=== episode {i} TRAIN (success={tr['success'][i]})"); summarize(tr,i,steps)
    print(f"=== episode {i} TARGET (success={tg['success'][i]})"); summarize(tg,i,steps)
```