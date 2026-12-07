HYPOTHESIS: the target cube is ~20% larger (half side 2.4-2.5 cm); the policy descends to a height learned for the smaller cube with a ~1.4 cm lateral offset, so the fingers/pads collide with the top of the wider cube, the descent stalls, and the policy closes the gripper early above/on the cube edge, tilting and dropping it.

In the matched episode 2, both environments follow identical approaches until t≈75 (eef 3.8 cm above cube centre, ~1.4 cm lateral offset, gripper fully open at ~8 cm). In training the eef continues down to 1 cm above the cube centre and closes at t≈90 (opening settles at 4.8 cm, lift succeeds). In the target the descent stalls at eef z=0.857 (0.8 cm above the cube top at 0.849), the cube starts rising/tilting (its z increases to 0.833 while the fingers close almost fully to 0.9 cm), i.e. the fingers squeeze the cube's top edge, then it drops and the policy never recovers (it oscillates between open/close for the rest of the episode). I will now print the step-by-step detail (t=70..110) of the gripper-to-cube vector components, eef velocity, cube yaw and the gripper command for several matched pairs to pin down whether the stall is a collision (eef stops descending while joint commands still push down) or a policy decision (command stops), and to see what observation change triggers the early close. If the eef stalls while the commanded joint targets still push downward, the collision explanation is confirmed.

```python
from scipy.spatial.transform import Rotation as R
def yaw(q):  # q = x,y,z,w
    return R.from_quat(q).as_euler('xyz')[2]
def trace2(o, a, i, steps):
    for t in steps:
        g = o[i,t,7:10]; lat = np.hypot(g[0],g[1])
        print('t=%3d eef=(%.4f,%.4f,%.4f) g2c=(%+.4f,%+.4f,%+.4f) lat=%.4f cubez=%.4f yaw=%+.2f qsum=%.4f a7=%+.2f a[0:7]=%s' % (
            t, *o[i,t,45:48], *g, lat, o[i,t,2], yaw(o[i,t,3:7]), o[i,t,56]-o[i,t,57], a[i,t,7], np.round(a[i,t,0:7],2)))
print('=== TRAIN ep 2 ==='); trace2(otr, atr, 2, range(70,100,2))
print('=== TARGET ep 2 ==='); trace2(otg, atg, 2, range(70,100,2))
```