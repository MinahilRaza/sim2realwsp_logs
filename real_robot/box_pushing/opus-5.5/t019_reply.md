HYPOTHESIS: The target's base velocity path (±0.15 cap, ~0.3-0.45 s extra lag) changes the robot's motion relative to the box. One possibility now under test is that the robot ends up moving the box with something other than its forearm (body or upper arm), producing uncontrolled rotation and over-rotation.

The training windows show the policy braking (reversing vx) at e ≈ 10-15° and the fast training robot stopping the box near e ≈ 2°. Target rollout 15, however, has an over-rotation from +19° to -25° during which the policy keeps commanding the same lateral push (raw vy ≈ -7 at e = -18°). The forearm point was not near the box (near_box = 0, forearm point 0.4 m to the side of the box centre) while the box kept rotating. So the box was apparently being moved by something other than the forearm. To test this, I will compute three things for every step in both environments: (1) whether the box is moving while near_box is false; (2) the clearance between the robot's base footprint (0.84 × 0.36 m) and the box footprint, from the pose data; and (3) the robot's position in the box frame. If, in the target, a much larger share of box motion happens with the forearm not near and the base close to the box (clearance ≈ 0), body contact is pushing the box uncontrollably. If not, the cause is elsewhere (e.g. the policy's own push choices).

```python
from shapely.geometry import Polygon
def rect(cx,cy,yaw,L,W):
    c,s=np.cos(yaw),np.sin(yaw); pts=np.array([[L/2,W/2],[-L/2,W/2],[-L/2,-W/2],[L/2,-W/2]])
    R=np.array([[c,-s],[s,c]]); return Polygon(pts@R.T+[cx,cy])
def clear_stats(bp, rp, near, every=5):
    # bp, rp: (n,3) box pose and robot pose; returns clearance array, box speed
    n=len(bp); idx=np.arange(0,n,every); cl=[]
    for i in idx:
        cl.append(rect(*bp[i],0.355,0.600).distance(rect(*rp[i],0.84,0.36)))
    return idx, np.array(cl)
rows=[]
for k in range(16):
    p=P[k]; bp=np.c_[p['box_pos[0]'],p['box_pos[1]'],p['box_yaw']]; rp=np.c_[p['robot_pos[0]'],p['robot_pos[1]'],p['robot_yaw']]
    near=tg['phases'][k,:len(p),0]; tt=p['t'].values
    w=25; ker=np.ones(w)/w; bx=np.convolve(bp[:,0],ker,'same'); by=np.convolve(bp[:,1],ker,'same'); sp=np.r_[0,np.hypot(np.diff(bx),np.diff(by))/np.maximum(np.diff(tt),1e-3)]
    idx,cl=clear_stats(bp,rp,near)
    mv=sp[idx]>0.03
    rows.append(dict(env='tg',k=k, clear_med=np.median(cl).round(3), frac_clear_lt05=(cl<0.05).mean().round(3), frac_moving_not_near=(mv&~near[idx]).sum()/max(mv.sum(),1), moving_clear_med=np.median(cl[mv]).round(3) if mv.any() else np.nan))
for k in range(16):
    n=int(tr['length'][k]); bp=tr['box_pose'][k,:n]; rp=tr['robot_pose'][k,:n]; near=tr['phases'][k,:n,0]
    sp=np.r_[0,np.hypot(*np.diff(bp[:,:2],axis=0).T)/0.02]
    idx,cl=clear_stats(bp,rp,near)
    mv=sp[idx]>0.03
    rows.append(dict(env='tr',k=k, clear_med=np.median(cl).round(3), frac_clear_lt05=(cl<0.05).mean().round(3), frac_moving_not_near=(mv&~near[idx]).sum()/max(mv.sum(),1), moving_clear_med=np.median(cl[mv]).round(3) if mv.any() else np.nan))
df=pd.DataFrame(rows); print(df.round(3).to_string())
print(df.groupby('env')[['clear_med','frac_clear_lt05','frac_moving_not_near','moving_clear_med']].mean().round(3))
```