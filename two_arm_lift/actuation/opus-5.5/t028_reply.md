HYPOTHESIS: robot0's joint damping is halved in the target environment. The resulting faster, less damped robot0 motion during approach and grasp disturbs the pot, and because robot0's commands are saturated during much of the approach, an additive in-network damping term can only partly restore the training motion.

The last run failed only because I had overwritten my yaw helper function with a loop variable in an earlier block, so the diagnostic itself has not run yet. I will rename the helper and rerun the same analysis. For each target and matched training episode, it finds the steps before both grasps hold where the pot translates (> 5 cm/s) or rotates (> 0.5 rad/s), and reports robot0's state at those moments: peak joint speed, fraction of saturated commands, distance to handle. It reports the same for robot1. Fast, saturated robot0 motion during pot pushes in target failures would mean saturation matters for success. Moderate unsaturated speeds would mean the additive damping acts where it matters.

```python
def quat_yaw(q): x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]; return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
def pot_events(d, e, tmax=150):
    o = d['obs'][e]; ph = d['phases'][e]
    vp = np.linalg.norm(np.diff(o[:tmax+1,0:2],axis=0),axis=1)/0.05
    yw = np.unwrap(quat_yaw(o[:tmax+1,3:7])); wy = np.abs(np.diff(yw))/0.05
    both = ph[:tmax,2] & ph[:tmax,3]
    m = (~both) & ((vp > 0.05) | (wy > 0.5))
    pre = preclip(W, o[:tmax])[:, 0:7]
    v0 = np.abs(o[:tmax,40:47]).max(1); d0 = np.linalg.norm(o[:tmax,13:16],axis=1); d1 = np.linalg.norm(o[:tmax,16:19],axis=1)
    v1 = np.abs(o[:tmax,90:97]).max(1)
    if m.sum()==0: return 0, None
    idx = np.where(m)[0]
    return m.sum(), dict(first=int(idx[0]), maxv0=float(v0[m].mean()), maxv1=float(v1[m].mean()), d0=float(d0[m].mean()), d1=float(d1[m].mean()), sat0=float((np.abs(pre[m])>1).mean()), potspeed=float(vp[m].mean()), yawrate=float(wy[m].mean()))
for e in range(20):
    for name,d in [('tr',tr),('tg',tg)]:
        n, info = pot_events(d,e)
        if info is None: print('seed %2d %s %s no pot motion before both grasps' % (e,name,'S' if d['success'][e] else 'F')); continue
        print('seed %2d %s %s n=%3d first=%3d pot v=%.2f yawrate=%.2f | r0 max|v|=%.3f sat=%.2f d0=%.3f | r1 max|v|=%.3f d1=%.3f' % (e,name,'S' if d['success'][e] else 'F', n, info['first'], info['potspeed'], info['yawrate'], info['maxv0'], info['sat0'], info['d0'], info['maxv1'], info['d1']))
```