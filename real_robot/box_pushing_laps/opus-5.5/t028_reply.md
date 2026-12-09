HYPOTHESIS: The policy runs on a strong self-feedback loop through last_action (by far its most influential input for vy and wz), with huge raw outputs (|vy| ≈ 4, |wz| ≈ 2.5). This commitment-and-switching scheme was tuned to a base that moves at 0.3 with about 0.1 s lag. On the robot the base moves at ≤ 0.15 with 0.2-0.45 s lag, so its committed pushes and sweeps land at the wrong time and place and rotate or push the box past the goal. It then has to circle the other way, which drives up laps.

The sensitivity scan shows that the inputs the policy reacts to are the same in both environments. last_action dominates the velocity outputs (0.23-0.27 raw change for a 0.1 sd perturbation, vs ≤ 0.07 for any geometric input), and base-velocity, gravity and arm-velocity feedback are negligible. So the policy does not notice that the robot is slower; it only sees the geometric consequences. A specific consequence to test is overshoot. In training the policy circles almost always one way (wz mean +0.8), while in the target the means are near zero. Next I'll measure, per rollout, how often the box yaw error and goal distance overshoot (yaw_err changing sign with the box passing the goal yaw), the share of time the robot circles clockwise vs counter-clockwise around the box, and the laps spent per unit of error reduced. Many more yaw-error sign changes and much CW circling in the target would confirm overshoot-driven reversals as the source of extra laps.

```python
def overshoot_stats(ye, ang_unwrapped, cm, dt=0.02):
    # ye: yaw error rad; count sign changes of ye when |ye| > 5deg on both sides
    s=np.sign(ye); big=np.abs(ye)>np.radians(5)
    ss=s[big]; n_sw=np.sum(ss[1:]!=ss[:-1])
    dang=np.diff(ang_unwrapped)
    ccw=np.sum(np.clip(dang,0,None)); cw=np.sum(np.clip(-dang,0,None))
    return dict(ye_sign_changes=n_sw, laps_ccw=ccw/2/np.pi, laps_cw=cw/2/np.pi, frac_cw=cw/(cw+ccw+1e-9))
rows=[]
for k in range(16):
    p=P[k]; pf=G['phase_first_step'][k]; end=pf[3] if pf[3]>=0 else len(p)-1
    bx=cols(p,'box_pos',3)[:,:2]; by=p.box_yaw.to_numpy(); rx=cols(p,'robot_pos',3)[:,:2]
    sm=laps_from(bx,by,rx,None)[:end]
    ye=p.yaw_err.to_numpy()[:end]
    rows.append(dict(env='target',k=k, **overshoot_stats(ye,sm,None)))
for e in range(100):
    n=int(T['length'][e]); pf=T['phase_first_step'][e]; end=pf[3] if pf[3]>=0 else n-1
    bp=T['box_pose'][e,:n]; rp=T['robot_pose'][e,:n]; g=T['goal'][e]
    sm=laps_from(bp[:,:2],bp[:,2],rp[:,:2],None)[:end]
    ye=((g[2]-bp[:,2]+np.pi)%(2*np.pi)-np.pi)[:end]
    rows.append(dict(env='train',k=e,succ=T['success'][e], **overshoot_stats(ye,sm,None)))
ov=pd.DataFrame(rows)
print(ov[ov.env=='target'].round(2).to_string())
print(ov[ov.env=='train'].head(16).round(2).to_string())
print('train success median', ov[(ov.env=='train')&(ov.succ==True)].median(numeric_only=True).round(2).to_dict())
```