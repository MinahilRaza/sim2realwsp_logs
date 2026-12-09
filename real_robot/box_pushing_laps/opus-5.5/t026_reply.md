HYPOTHESIS: Target box speeds look like training (median 0.07-0.12 vs 0.116 m/s while moving), but in the target the box moves while the forearm is not near in 18-44% of non-contact steps, vs 9% in training. This is either mocap jitter or the box sliding or rocking on after contact on the real floor; the velocity clip and latency remain the confirmed command-path differences.

Box speeds and contact-run lengths in the target are not obviously worse than in training. Contact runs are even longer (median 0.3-5 s vs 1.05 s), but they occur less often (4-13 vs 12.9 per minute). The anomaly is box motion without forearm proximity. Before treating it as physics I'll check mocap noise. I'll measure the apparent box speed in the target before the robot first comes near (the box should be still), and look at box displacement versus time after each contact run ends: how far and how long it keeps going. I'll also check z/tilt of the box from box_quat to see whether it rocks. A non-zero apparent speed with the box at rest means the 0.03 m/s threshold is noise-limited and box physics is not the issue. Clear post-contact slides or tilting would point to box/floor dynamics.

```python
def quat_tilt(q):  # xyzw -> tilt angle from vertical (deg)
    x,y,z,w=q.T; zz=1-2*(x*x+y*y); return np.degrees(np.arccos(np.clip(zz,-1,1)))
for k in range(16):
    p=P[k]; t=p.t.to_numpy(); bxy=cols(p,'box_pos',3)[:,:2]; bs=box_speed(bxy,t)
    pf=G['phase_first_step'][k]; nb=pf[0] if pf[0]>0 else 0
    pre=bs[5:max(6,nb)]
    tilt=quat_tilt(cols(p,'box_quat_xyzw',4)); bz=p['box_pos[2]'].to_numpy()
    near=G['phases'][k,:len(p),0].astype(bool)
    L,s,e=runs(near); sl=[]
    for ee_ in e[L>=10]:
        if ee_+50<len(p): sl.append(np.hypot(*(bxy[ee_+50]-bxy[ee_])))
    print(f'{k:2d} pre-contact n={len(pre)} bspd med={np.nanmedian(pre) if len(pre) else np.nan:.4f} p90={np.nanpercentile(pre,90) if len(pre) else np.nan:.4f} | '
          f'tilt med={np.nanmedian(tilt):.2f} p99={np.nanpercentile(tilt,99):.2f} max={np.nanmax(tilt):.2f} | box z med={np.nanmedian(bz):.3f} | slide 1s after contact med={np.median(sl) if sl else np.nan:.3f}')
# training: slide after contact
sl=[]
for e in range(100):
    n=int(T['length'][e]); bxy=T['box_pose'][e,:n,:2]; near=T['phases'][e,:n,0].astype(bool); L,s,e_=runs(near)
    for ee_ in e_[L>=10]:
        if ee_+50<n: sl.append(np.hypot(*(bxy[ee_+50]-bxy[ee_])))
print('TRAIN slide 1s after contact median',np.median(sl), 'p90',np.percentile(sl,90))
```