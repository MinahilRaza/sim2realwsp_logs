HYPOTHESIS: the target cube's contact is stiffer/less penetrable (and possibly heavier), so the fingers sink less into the cube than in training and the policy's grasp has less margin; the joint-2 hold residual also shows more sag in the target (0.0053 vs 0.0029 rad/step).

The shoulder joint residual during holding is about twice as large in the target (joint 2: 0.0087 vs 0.0035 in ep0; 0.0088 vs 0.0037 in ep8), which is weak evidence for extra load, but the residual mixes commanded motion with tracking error. To quantify the contact difference properly I must account for the cube's yaw relative to the gripper: the finger separation at grasp should equal the cube's cross-section width s·(|cosθ|+|sinθ|) minus penetration. I will compute the cube side from its resting z, the cube yaw relative to the eef yaw from the quaternions, the expected width, and the penetration (expected − measured separation) at several hold times for both environments; if the target shows consistently smaller penetration, the contact is stiffer (heavier cube or harder contact parameters).

```python
from scipy.spatial.transform import Rotation as Rot
def yaw_of(q):  # q = x,y,z,w
    return Rot.from_quat(q).as_euler('zyx')[0]
rows=[]
for i in range(20):
    side = 2*(otr[i,0,2]-0.80)
    for name,R in [('tr',tr),('tg',tg)]:
        O=R['obs'][i]; held=R['is_success'][i].astype(bool)
        if held.sum()<30: rows.append([i,name,round(side,4),np.nan,np.nan,np.nan,np.nan,np.nan]); continue
        t0=np.where(held)[0][0]
        out=[]
        for t in [t0+3, t0+30, t0+100, 499]:
            t=min(t,499)
            if not held[t]: out.append(np.nan); continue
            yc = yaw_of(O[t,3:7]); ye = yaw_of(O[t,48:52])
            th = yc-ye
            w = side*(abs(np.cos(th))+abs(np.sin(th)))
            sep = O[t,56]-O[t,57]
            out.append(round(w-sep,4))
        yc = yaw_of(O[t0+3,3:7]); ye = yaw_of(O[t0+3,48:52])
        rows.append([i,name,round(side,4),round(np.degrees((yc-ye)%(np.pi/2)),1),*out])
df=pd.DataFrame(rows,columns=['ep','env','side','relyaw_deg','pen+3','pen+30','pen+100','pen_end'])
print(df.to_string(index=False))
```