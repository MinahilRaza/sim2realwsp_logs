HYPOTHESIS: Observation-side tilt is ruled out: removing the box-marker tilt, adding the training base pitch, raising ee_z and restoring gravity together change the actions by at most 0.04 and flip vy/wz signs in ≤ 2% of steps. The remaining cause is the command path: per-axis clipping at ±0.15 pins the circling radius at about 1.0 m exactly when the policy asks for a wider, gentler turn, and with the extra latency this rotates the box past the goal.

The target rollouts showed the policy often intends a wider circle than it gets (intended radius upper quartile about 2.3 m, realized about 1.0 m). Next I'll test whether this distortion causes the geometric divergence. I'll bin circling steps by intended radius (from act_vel) and compare, over the following 1 s, the change of the box bearing in the robot frame and of the robot-box distance. For target steps with intended radius > 1.5 m, the realized radius is pinned near 1.0; for training steps the realized radius equals the intended one. If target steps with intended r > 1.5 show the robot over-rotating toward the box (bearing swinging, distance shrinking or contact kicks) while training steps with the same intent do not, the clip-induced distortion is confirmed as the driver of over-rotation.

```python
def bearing_dist(box_xy, rob_xy, rob_yaw):
    d=box_xy-rob_xy; c,s=np.cos(rob_yaw),np.sin(rob_yaw)
    bx=c*d[:,0]+s*d[:,1]; by=-s*d[:,0]+c*d[:,1]
    return np.unwrap(np.arctan2(by,bx)), np.hypot(bx,by)
def resp(intended, bear, dist, boxyaw, H=50):
    m=(np.abs(intended[:,1])>0.05)&(np.abs(intended[:,2])>0.05)&(np.sign(intended[:,1])!=np.sign(intended[:,2]))
    r=np.where(m, np.abs(intended[:,1])/np.maximum(np.abs(intended[:,2]),1e-6), np.nan)
    idx=np.arange(len(r)-H); ok=~np.isnan(r[idx])
    i=idx[ok]; sgn=np.sign(intended[i,2])  # normalise by circling direction
    db=(bear[i+H]-bear[i])*sgn; dd=dist[i+H]-dist[i]; dyaw=np.abs(np.unwrap(boxyaw)[i+H]-np.unwrap(boxyaw)[i])
    return r[i], np.degrees(db), dd, np.degrees(dyaw)
bins=[0,0.9,1.1,1.5,2.5,10]
def tab(R,DB,DD,DY,label):
    rows=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        m=(R>=lo)&(R<hi)
        rows.append(dict(env=label,r_bin=f'{lo}-{hi}',n=m.sum(),dbear_1s=np.median(DB[m]),ddist_1s=np.median(DD[m]),box_dyaw_1s=np.median(DY[m])))
    return rows
acc={'train':[[],[],[],[]],'target':[[],[],[],[]]}
for e in range(100):
    n=int(T['length'][e]); b,dist=bearing_dist(T['box_pose'][e,:n,:2],T['robot_pose'][e,:n,:2],T['robot_pose'][e,:n,2])
    for L,v in zip(acc['train'],resp(T['vel_command'][e,:n],b,dist,T['box_pose'][e,:n,2])): L.append(v)
for k in range(16):
    p=P[k]; b,dist=bearing_dist(cols(p,'box_pos',3)[:,:2],cols(p,'robot_pos',3)[:,:2],p.robot_yaw.to_numpy())
    for L,v in zip(acc['target'],resp(cols(p,'act_vel',3),b,dist,p.box_yaw.to_numpy())): L.append(v)
rows=[]
for env in acc: rows+=tab(*[np.concatenate(x) for x in acc[env]],env)
print(pd.DataFrame(rows).round(3).to_string())
```