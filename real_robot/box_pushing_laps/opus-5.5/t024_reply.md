HYPOTHESIS: The radius-pinning idea is only partly right: training also pins the commanded radius at 1.0 m in 62% of circling steps. What differs is that on the robot the policy keeps about 0.1 m farther from the box (median 1.07-1.17 vs 1.03 m) with far less forearm proximity (near 0.14-0.39 vs 0.35 during circling). This points to reduced arm reach (sh1 cap, level body) together with the velocity clip and latency.

Training's circling also pins the commanded radius at 1.0 m most of the time (both components saturated at 0.3), so per-axis clipping alone does not break the push mode. In the target, however, the policy often intends larger radii (upper quartile 1.9-2.5 vs training's 1.33). The clip discards that, and the robot circles about 10 cm farther out with less contact. A smaller arm reach on the real robot would explain the farther stance: sh1 stuck about 0.12 rad lower and the body not pitched. To check, I'll reconstruct the horizontal forearm-point position in the robot base frame (ee_to_box + box centre in base frame from the poses) in both environments. I'll compare it at matched arm commands and also overall. If the target forearm point sits measurably closer to the body (smaller forward reach), the robot needs to stand closer to make contact. That would explain the missing contact and repeated sweeps, and would suggest an edit to how far the policy keeps from the box.

```python
def fp_base(ee, box_xy, rob_xy, rob_yaw):
    d=box_xy-rob_xy; c,s=np.cos(rob_yaw),np.sin(rob_yaw)
    bb=np.c_[c*d[:,0]+s*d[:,1], -s*d[:,0]+c*d[:,1]]
    return ee[:,:2]+bb, bb
FPtr=[];ARtr=[];BBtr=[]
for e in range(100):
    n=int(T['length'][e]); o=T['obs'][e,:n]
    fp,bb=fp_base(o[:,19:22], T['box_pose'][e,:n,:2], T['robot_pose'][e,:n,:2], T['robot_pose'][e,:n,2])
    FPtr.append(fp); ARtr.append(o[:,9:14]); BBtr.append(bb)
FPtr=np.concatenate(FPtr); ARtr=np.concatenate(ARtr); BBtr=np.concatenate(BBtr)
FPtg=[];ARtg=[];BBtg=[]
for k in range(16):
    p=P[k]; o=G['obs'][k,:len(p)]
    fp,bb=fp_base(o[:,19:22], cols(p,'box_pos',3)[:,:2], cols(p,'robot_pos',3)[:,:2], p.robot_yaw.to_numpy())
    FPtg.append(fp); ARtg.append(o[:,9:14]); BBtg.append(bb)
FPtg=np.concatenate(FPtg); ARtg=np.concatenate(ARtg); BBtg=np.concatenate(BBtg)
print('forearm pt in base frame (x,y) pct 10/50/90 train\n',np.round(np.percentile(FPtr,[10,50,90],0),3))
print('target\n',np.round(np.percentile(FPtg,[10,50,90],0),3))
# matched arm config: nearest-neighbour on arm_q_rel excluding sh1
from sklearn.neighbors import NearestNeighbors
idx=[0,2,3,4]
nnm=NearestNeighbors(n_neighbors=1).fit(ARtr[::5][:,idx])
dist,ii=nnm.kneighbors(ARtg[::10][:,idx])
ok=dist[:,0]<0.05
d=FPtg[::10][ok]-FPtr[::5][ii[ok,0]]
print('matched (sh0,el0,el1,wr0) n=%d: target-train forearm pt dx,dy median'%ok.sum(), np.round(np.median(d,0),3), 'sh1 diff', np.round(np.median(ARtg[::10][ok,1]-ARtr[::5][ii[ok,0],1]),3))
```