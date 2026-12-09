HYPOTHESIS: The main cause is the target controller's ±0.15 per-component velocity cap, which distorts the direction and curvature of the base commands and halves their speed. Together with the real Spot's longer actuation lag (vy 0.5 s), this warps the paths of a strongly self-latching policy. Fix A+B (saved, verified: only W0 columns 0, 1, 5, 34-36 and W3/b3 rows 0-2 changed) removes the distortion and makes the closed loop a time-scaled copy of training.

The saved edit reproduces the intended network exactly, and nothing else in the weights changed. I still want to see, on a concrete case, how far the cap's distortion explains a target failure. Rollout 15 is the clearest: training solved it in 3.9 s with one push, while the target needed 60.8 s, although its first push brought the corner error to 0.3 m within 4 s. I will put the first 10 s of training rollout 15 next to the target rollout at matching progress. The comparison covers intended commands, executed commands (target cap vs what A would execute), robot position and heading in the box frame, and the box's goal distance and yaw error. If the target's executed commands deviate in direction from the intended ones during the first push, pushing the box off-line, the distortion explains the divergence and A should help here. If commands are identical in direction (all saturated) and the box still responds differently, the divergence comes from the box physics or lag, which A does not fix.

```python
def tl_train(k, t_end, every=0.25):
    n=int(tr['length'][k]); o=tr['obs'][k,:n]; a=tr['actions'][k,:n]; bp=tr['box_pose'][k,:n]; rp=tr['robot_pose'][k,:n]
    rows=[]
    for i in np.arange(0, min(n, int(t_end/0.02)), int(every/0.02)):
        d=rp[i,:2]-bp[i,:2]; cb,sb=np.cos(bp[i,2]),np.sin(bp[i,2])
        rows.append(dict(t=round(i*0.02,2), cmax=tr['corner_error'][k,i].max().round(2), e=np.rad2deg(np.arctan2(o[i,44],o[i,45])).round(0), gd=np.hypot(o[i,31],o[i,32]).round(2),
            rx=(cb*d[0]+sb*d[1]).round(2), ry=(-sb*d[0]+cb*d[1]).round(2), ryaw=np.rad2deg(np.angle(np.exp(1j*(rp[i,2]-bp[i,2])))).round(0),
            int_cmd=np.round(0.3*np.clip(a[i,:3],-1,1),2).tolist(), F=tr['forearm_force'][k,i,0].round(0)))
    return pd.DataFrame(rows)
def tl_target(k, t_end, every=0.5):
    p=P[k]; o=arr(p,'obs',46); a=arr(p,'raw',8); tt=p['t'].values-p['t'].values[0]
    bp=np.c_[p['box_pos[0]'],p['box_pos[1]'],p['box_yaw']]; rp=np.c_[p['robot_pos[0]'],p['robot_pos[1]'],p['robot_yaw']]
    rows=[]
    for t0 in np.arange(0,t_end,every):
        i=np.searchsorted(tt,t0)
        d=rp[i,:2]-bp[i,:2]; cb,sb=np.cos(bp[i,2]),np.sin(bp[i,2])
        rows.append(dict(t=round(tt[i],2), cmax=p['corner_max'][i].round(2), e=np.rad2deg(np.arctan2(o[i,44],o[i,45])).round(0), gd=np.hypot(o[i,31],o[i,32]).round(2),
            rx=(cb*d[0]+sb*d[1]).round(2), ry=(-sb*d[0]+cb*d[1]).round(2), ryaw=np.rad2deg(np.angle(np.exp(1j*(rp[i,2]-bp[i,2])))).round(0),
            int_cmd=np.round(0.3*np.clip(a[i,:3],-1,1),2).tolist(), exec_cap=np.round(np.clip(0.3*np.clip(a[i,:3],-1,1),-.15,.15),2).tolist(), exec_A=np.round(0.15*np.clip(a[i,:3],-1,1),2).tolist()))
    return pd.DataFrame(rows)
print('TRAIN 15'); print(tl_train(15, 4.5).to_string())
print('TARGET 15'); print(tl_target(15, 9.5).to_string())
```