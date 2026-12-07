HYPOTHESIS: the target gripper holds the handle less firmly—most consistently explained by a weaker finger actuator (finger 1 yields under pull load; finger 1 cannot open under load in target ep 5; free-motion opening ~20% slower)—though lower pad–handle friction remains an alternative I must rule out via the direction of the slip

In target ep 5 finger 1 stays at 0.023 while opening is commanded (its training twin opens to 0.031–0.037 in the same geometry) and finger 2 opens fully, so finger 1 is held by a load it cannot overcome; in ep 14 finger 1 is forced to 0.040 at t≈115 while the handle sits 2.4 cm off-centre. To separate actuator weakness (handle displacement along the finger closing axis) from friction loss (displacement tangential to the pads), I will compute the gripper's finger axis in the world frame from eef_quat and project the handle-relative displacement during each target slip onto the normal (finger) axis and the two tangential axes.

```python
def quat_to_R(q):  # q = (x,y,z,w)
    x,y,z,w=q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
# check which quaternion field is unit and plausible
o=tg['obs'][4]; print('eef_quat t=160', np.round(o[160,52:56],3), 'norm', np.linalg.norm(o[160,52:56]).round(3), '| site', np.round(o[160,56:60],3))
for e in [0,3,4,6,8,10,12,15,18,19]:
    o=tg['obs'][e]; hq=o[:,13]; t_turn=np.argmax(hq>1.5); q0=o[:,60]
    cand=np.where((q0>=0.038)&(np.arange(500)>=t_turn-15))[0]; ts=cand[0]
    below=np.where((q0<0.030)&(np.arange(500)<ts))[0]; t0=below[-1]
    R=quat_to_R(o[t0,52:56])  # columns = gripper axes in world
    d=o[ts,10:13]-o[t0,10:13]   # handle displacement relative to eef (world)
    loc=R.T@d
    print(f'ep {e}: slip {t0}->{ts}  world d={np.round(d,4)}  gripper-frame d (x,y,z)={np.round(loc,4)}  |d|={np.linalg.norm(d):.4f}  dq0={q0[ts]-q0[t0]:.4f}  gripper y-axis in world={np.round(R[:,1],2)} z-axis={np.round(R[:,2],2)}')
```