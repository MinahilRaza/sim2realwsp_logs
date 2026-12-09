HYPOTHESIS: The target's base velocity path (±0.15 cap, ~0.3-0.45 s extra lag) changes the robot's motion relative to the box. One possibility under test is that the robot moves the box with its body instead of its forearm, producing uncontrolled rotation.

shapely is not installed, so I will write the rectangle-to-rectangle distance myself: a separating-axis test for overlap, and otherwise the minimum vertex-to-edge distance. The test is unchanged. I want the share of box motion that happens with the forearm point not near the box, and the base-to-box clearance, in training and target. If the target shows much more box motion without forearm proximity and with near-zero base clearance, body contact is pushing the box uncontrollably.

```python
def corners(cx,cy,yaw,L,W):
    c,s=np.cos(yaw),np.sin(yaw); pts=np.array([[L/2,W/2],[-L/2,W/2],[-L/2,-W/2],[L/2,-W/2]])
    return pts@np.array([[c,-s],[s,c]]).T+[cx,cy]
def seg_pt(p,a,b):
    ab=b-a; t=np.clip(np.dot(p-a,ab)/np.dot(ab,ab),0,1); return np.linalg.norm(p-(a+t*ab))
def overlap(A,B):
    for P_ in (A,B):
        for i in range(4):
            e=P_[(i+1)%4]-P_[i]; nrm=np.array([-e[1],e[0]])
            pa=A@nrm; pb=B@nrm
            if pa.max()<pb.min() or pb.max()<pa.min(): return False
    return True
def rdist(A,B):
    if overlap(A,B): return 0.0
    d=min(seg_pt(A[i],B[j],B[(j+1)%4]) for i in range(4) for j in range(4))
    return min(d, min(seg_pt(B[i],A[j],A[(j+1)%4]) for i in range(4) for j in range(4)))
def clear_arr(bp,rp,idx): return np.array([rdist(corners(*bp[i],0.355,0.600),corners(*rp[i],0.84,0.36)) for i in idx])
rows=[]
for k in range(16):
    p=P[k]; bp=np.c_[p['box_pos[0]'],p['box_pos[1]'],p['box_yaw']]; rp=np.c_[p['robot_pos[0]'],p['robot_pos[1]'],p['robot_yaw']]
    near=tg['phases'][k,:len(p),0]; tt=p['t'].values
    w=25; ker=np.ones(w)/w; bx=np.convolve(bp[:,0],ker,'same'); by=np.convolve(bp[:,1],ker,'same'); sp=np.r_[0,np.hypot(np.diff(bx),np.diff(by))/np.maximum(np.diff(tt),1e-3)]
    idx=np.arange(0,len(p),5); cl=clear_arr(bp,rp,idx); mv=sp[idx]>0.03
    rows.append(dict(env='tg',k=k, clear_med=np.median(cl), frac_clear_lt05=(cl<0.05).mean(), frac_mv_not_near=(mv&~near[idx]).sum()/max(mv.sum(),1), mv_clear_med=np.median(cl[mv]) if mv.any() else np.nan, frac_mv_clear0=(mv&(cl<0.02)).sum()/max(mv.sum(),1)))
for k in range(16):
    n=int(tr['length'][k]); bp=tr['box_pose'][k,:n]; rp=tr['robot_pose'][k,:n]; near=tr['phases'][k,:n,0]
    sp=np.r_[0,np.hypot(*np.diff(bp[:,:2],axis=0).T)/0.02]
    idx=np.arange(0,n,5); cl=clear_arr(bp,rp,idx); mv=sp[idx]>0.03
    rows.append(dict(env='tr',k=k, clear_med=np.median(cl), frac_clear_lt05=(cl<0.05).mean(), frac_mv_not_near=(mv&~near[idx]).sum()/max(mv.sum(),1), mv_clear_med=np.median(cl[mv]) if mv.any() else np.nan, frac_mv_clear0=(mv&(cl<0.02)).sum()/max(mv.sum(),1)))
df=pd.DataFrame(rows); print(df.round(3).to_string())
print(df.groupby('env')[['clear_med','frac_clear_lt05','frac_mv_not_near','mv_clear_med','frac_mv_clear0']].mean().round(3))
```