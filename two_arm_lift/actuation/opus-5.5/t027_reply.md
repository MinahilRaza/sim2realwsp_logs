HYPOTHESIS: robot0's joint damping is halved in the target environment. The resulting faster, less damped robot0 motion during approach and grasp disturbs the pot (failures show 6–8 cm pot shifts), and because robot0's commands are saturated during much of the approach, an additive in-network damping term can only partly restore the training motion.

Among the additive laws, the discrete-step match (s = 0.87, K = 2.0) is best on both metrics: one-step mismatch 0.0115, 8-step closed-loop distance 0.48–0.55. The torque-equivalent variants (K = 2.83) are slightly worse, so I keep s = 0.87, K = 2.0. In free-motion target states, 37% of robot0's joint-steps are saturated, three quarters of those while driving. That is why V1 recovers only part of V2's improvement. Before engineering anything more (such as a speed limiter, which would over-damp normal-speed motion), I want to see where the target failures actually originate. For each target episode I will find when the pot is pushed or rotated before both grasps hold. At those moments I will record what robot0 is doing (speed, saturation, distance to its handle, gripper command), in target and matched training episodes. Pot pushes coinciding with fast, saturated robot0 motion near the handle would mean saturation matters for success and argue for extra speed limiting. Pushes at moderate, unsaturated speeds would mean A's correction acts where it matters.

```python
def pot_events(d, e, tmax=150):
    o = d['obs'][e]; ph = d['phases'][e]
    vp = np.linalg.norm(np.diff(o[:tmax+1,0:2],axis=0),axis=1)/0.05   # pot xy speed
    yw = np.unwrap(yaw(o[:tmax+1,3:7])); wy = np.abs(np.diff(yw))/0.05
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
        print('seed %2d %s %s n=%3d first=%3d pot v=%.2f m/s yawrate=%.2f | robot0 max|v|=%.3f sat=%.2f d0=%.3f | robot1 max|v|=%.3f d1=%.3f' % (e,name,'S' if d['success'][e] else 'F', n, info['first'], info['potspeed'], info['yawrate'], info['maxv0'], info['sat0'], info['d0'], info['maxv1'], info['d1']))
```