HYPOTHESIS: The policy's base outputs are far beyond saturation (raw vy up to -8.6, wz up to 6.6). With the ±0.15 clip and the extra latency on the robot, it approaches and hits the box in jerky bursts, and the box is knocked through the goal at 0.3-0.7 m/s and then left off-goal. Arm or contact geometry may also differ (the box moves while the forearm point is more than 0.12 m away).

In target rollout 5 the box enters the goal region at 0.4-0.5 m/s and immediately drifts out again. The robot then sits 1.1-1.3 m from the box centre with saturated sideways and yaw commands; later the box is knocked again at 0.7 m/s and pushed 0.18 m off. Most strikingly, the box moves fast while near=0 (forearm point 0.5 m from the box centre), so something other than the forearm-face contact may be pushing it. Next I'll compare training and target distributions for: raw velocity-action magnitudes; box speed while moving; the share of box-moving steps with near=1; robot-box distance; and arm tracking (actual arm_q vs arm target). If the training policy also outputs |raw| >> 1 and moves the box at similar speeds, the difference lies in the robot's response, not the policy's intent. If the box speeds and contact geometry differ strongly, the push mechanics changed.

```python
def stats_train():
    r=[]
    for e in range(100):
        n=int(T['length'][e]); a=T['actions'][e,:n]; bp=T['box_pose'][e,:n]; rp=T['robot_pose'][e,:n]; ph=T['phases'][e,:n]
        bs=np.r_[0,np.hypot(*np.diff(bp[:,:2],axis=0).T)]/0.02
        mov=bs>0.02
        r.append(dict(absraw_v=np.median(np.abs(a[:,:3])), absraw_arm=np.median(np.abs(a[:,3:])), sat_v=np.mean(np.abs(a[:,:3])>1),
                      bspd_mov=np.median(bs[mov]) if mov.any() else np.nan, bspd90=np.percentile(bs[mov],90) if mov.any() else np.nan,
                      near_when_mov=ph[mov,0].mean() if mov.any() else np.nan, frac_mov=mov.mean(),
                      rbd_mov=np.median(np.hypot(*(rp[mov,:2]-bp[mov,:2]).T)) if mov.any() else np.nan,
                      ff_when_mov=np.median(T['forearm_force'][e,:n][mov]) if mov.any() else np.nan))
    return pd.DataFrame(r)
def stats_target():
    r=[]
    for k,p in enumerate(P):
        n=len(p); a=G['actions'][k,:n]; ph=G['phases'][k,:n]
        bx=cols(p,'box_pos',3)[:,:2]; rx=cols(p,'robot_pos',3)[:,:2]
        bs=np.r_[0,np.hypot(*np.diff(bx,axis=0).T)]/np.r_[0.02,np.diff(p.t)]
        mov=bs>0.02
        r.append(dict(absraw_v=np.median(np.abs(a[:,:3])), absraw_arm=np.median(np.abs(a[:,3:])), sat_v=np.mean(np.abs(a[:,:3])>1),
                      bspd_mov=np.median(bs[mov]), bspd90=np.percentile(bs[mov],90), near_when_mov=ph[mov,0].mean(), frac_mov=mov.mean(),
                      rbd_mov=np.median(np.hypot(*(rx[mov]-bx[mov]).T))))
    return pd.DataFrame(r)
st_tr=stats_train(); st_tg=stats_target()
print('TRAIN median over rollouts\n', st_tr.median().round(3)); print('TARGET\n', st_tg.round(3).to_string())
```