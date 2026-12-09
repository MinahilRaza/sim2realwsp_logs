HYPOTHESIS: In the target environment the arm reaches the goal but then oscillates around it, most likely because the 10 Hz SDK trajectory command path changes the lag and tracking dynamics. One alternative still needs checking: the high observed fingertip speed may be partly noise in the robot's joint-velocity readings.

The last result is clear. For goals 1–3 the target rollouts get within 0.012–0.04 m as fast as training. After that the observed fingertip speed averages 0.21–0.36 m/s (peaks up to 1.0 m/s), versus 0.03–0.04 m/s in training. Distance stays around 0.04–0.05 m, so `holding` holds only 1–30% of the time. Goal 0 never comes within 0.05 m in either environment (min ~0.064–0.075 m); this is a reachability or accuracy limit that is not specific to the target. Before going further I must check whether the speed is real motion or a velocity-measurement artifact. I will compare the observed tip_vel with the finite-difference speed of the fingertip position (target_b − err5/5) using the recorded timestamps, and check the loop timing. If the finite-difference speed is also high, the arm really oscillates. If it is low, the problem is in the velocity observation, which would call for a very different fix.

```python
def tip_pos(D, e):
    L=int(D['length'][e]); o=D['obs'][e,:L]
    return o[:,F['hist5_target_b']] - o[:,F['hist5_err5']]/5
for D,name,es in [(tr,'TR',[1,2,3]),(tg,'TG',[1,2,3,5,6,9])]:
    for e in es:
        L=int(D['length'][e]); p=tip_pos(D,e); t=D['t'][e,:L]
        dt=np.diff(t); vfd=np.linalg.norm(np.diff(p,axis=0),axis=1)/np.where(dt>0,dt,0.02)
        vfd02=np.linalg.norm(np.diff(p,axis=0),axis=1)/0.02
        d,v=dist_speed(D,e)
        n0=int(np.argmax(d<0.05))
        print(f"{name}{e:2d} dt mean {dt.mean():.4f} std {dt.std():.4f} min {dt.min():.4f} max {dt.max():.4f} | after near: obs v mean {v[n0:].mean():.3f}, fd v(0.02) mean {vfd02[n0:].mean():.3f}, fd v(t) mean {vfd[n0:].mean():.3f}; corr {np.corrcoef(v[n0+1:], vfd02[n0:])[0,1]:.2f}")
```