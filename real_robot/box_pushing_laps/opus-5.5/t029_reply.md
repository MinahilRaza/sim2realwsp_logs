HYPOTHESIS: In the target the box repeatedly overshoots the goal yaw: the yaw error changes sign 3-11 times per run vs 0 in successful training runs. The policy then has to circle the opposite way (target circling is about 50% clockwise vs about 19% in training), and these reversals multiply the laps. The overshoot most plausibly comes from the policy's pushes and sweeps acting on a robot whose base response is clipped and delayed, so it cannot stop the rotation in time.

This is the clearest behavioural difference so far. Training runs rotate the box monotonically toward the goal yaw and circle in one direction. Target runs repeatedly rotate it past the goal and reverse, with the clockwise share of circling about equal to the counter-clockwise share. To pin down where the overshoot comes from, I'll measure the box's rotation dynamics in both environments: box yaw-rate distribution while rotating, yaw change per contact episode, and whether rotation continues after contact ends (coasting). I'll also check what the robot's base and arm do in the 1 s before a sign change of the yaw error. If target yaw rates and per-episode rotations are similar to training but rotation stops late relative to the policy's command reversal, the lag is responsible. If the box rotates much more per push or keeps turning after contact, box/floor physics is.

```python
def yaw_rate(yaw, t, w=5):
    y=np.unwrap(yaw); r=np.full(len(y),np.nan); r[w:]=(y[w:]-y[:-w])/(t[w:]-t[:-w]); return r
rows=[]
for k in range(16):
    p=P[k]; t=p.t.to_numpy(); yr=yaw_rate(p.box_yaw.to_numpy(),t); near=G['phases'][k,:len(p),0].astype(bool)
    rot=np.abs(yr)>np.radians(3)
    L,s,e=runs(near); after=[]
    y=np.unwrap(p.box_yaw.to_numpy())
    per_ep=[abs(y[min(ee+0,len(y)-1)]-y[ss]) for ss,ee,l in zip(s,e,L) if l>=10]
    for ee_ in e[L>=10]:
        if ee_+50<len(p): after.append(abs(y[ee_+50]-y[ee_]))
    rows.append(dict(env='target',k=k, yr_p50=np.degrees(np.nanmedian(np.abs(yr[rot]))), yr_p90=np.degrees(np.nanpercentile(np.abs(yr[rot]),90)),
                     frac_rot=np.nanmean(rot), rot_given_notnear=np.nanmean(rot[~near]), deg_per_contact=np.degrees(np.median(per_ep)) if per_ep else np.nan,
                     deg_1s_after=np.degrees(np.median(after)) if after else np.nan))
for e_ in range(100):
    n=int(T['length'][e_]); t=np.arange(n)*0.02; yr=yaw_rate(T['box_pose'][e_,:n,2],t); near=T['phases'][e_,:n,0].astype(bool)
    rot=np.abs(yr)>np.radians(3); L,s,e=runs(near); y=np.unwrap(T['box_pose'][e_,:n,2])
    per_ep=[abs(y[min(ee,n-1)]-y[ss]) for ss,ee,l in zip(s,e,L) if l>=10]
    after=[abs(y[ee+50]-y[ee]) for ee in e[L>=10] if ee+50<n]
    rows.append(dict(env='train',k=e_, yr_p50=np.degrees(np.nanmedian(np.abs(yr[rot]))) if rot.any() else np.nan, yr_p90=np.degrees(np.nanpercentile(np.abs(yr[rot]),90)) if rot.any() else np.nan,
                     frac_rot=np.nanmean(rot), rot_given_notnear=np.nanmean(rot[~near]), deg_per_contact=np.degrees(np.median(per_ep)) if per_ep else np.nan,
                     deg_1s_after=np.degrees(np.median(after)) if after else np.nan))
yy=pd.DataFrame(rows)
print(yy[yy.env=='target'].round(2).to_string()); print('TRAIN median\n', yy[yy.env=='train'].median(numeric_only=True).round(2).to_string())
```