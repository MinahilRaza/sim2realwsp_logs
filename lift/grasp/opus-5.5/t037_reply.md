HYPOTHESIS: The target cube is about 3× heavier. The policy's payload compensation is sized for the light cube (stalls/sag, addressed by Fix A), and heavy cubes rotate out of marginal grasps. A cube rolled onto a side face (tilt 90°) is physically equivalent but reads as an unfamiliar quaternion, which drives the closed-gripper deadlock.

The last run only printed the cube_quat normalisation means (x, y ≈ 0.005; z ≈ 0.62; w ≈ 0.013), which hints that training cubes cover a limited range of yaw quaternions. To build a correct symmetry-equivalent counterfactual, I need the training distribution of cube quaternions: the yaw range at the start, the per-component variance used for normalisation, and the clip value. Then I can choose, among the 24 orientations equivalent under the cube's symmetry, the one that lies inside that distribution. I will print the normalisation stats for the quaternion and the initial-quaternion range over the 100 training episodes, then run the canonicalisation counterfactual on the deadlocked states in the same block. If the counterfactual makes a7 negative (reopen) in the deadlocked states, the orientation reading causes the deadlock.

```python
om=NORM['obs_mean']; ov=NORM['obs_var']; print('keys',list(NORM.keys()), 'clip', NORM.get('clip_obs'), 'eps', NORM.get('epsilon'))
print('quat mean', om[3:7].round(4), 'std', np.sqrt(ov[3:7]).round(4))
q0=Otr[:,10,3:7]; print('initial quats x,y,z,w ranges', q0.min(0).round(3), q0.max(0).round(3))
yaw0=2*np.arctan2(q0[:,2],q0[:,3]); print('initial yaw deg range', np.degrees(yaw0).min().round(1), np.degrees(yaw0).max().round(1))
# quaternion utilities (x,y,z,w)
def qmul(a,b):
    ax,ay,az,aw=a[...,0],a[...,1],a[...,2],a[...,3]; bx,by,bz,bw=b[...,0],b[...,1],b[...,2],b[...,3]
    return np.stack([aw*bx+ax*bw+ay*bz-az*by, aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw, aw*bw-ax*bx-ay*by-az*bz],-1)
from scipy.spatial.transform import Rotation as Rot
sym = Rot.create_group('O').as_quat()   # 24 cube symmetries, (x,y,z,w)
def canon(q, ref_yaw_range=(yaw0.min(), yaw0.max())):
    cands = qmul(np.repeat(q[None],24,0), sym)
    cands = cands*np.sign(cands[:,3:4]+1e-12)
    zz = 1-2*(cands[:,0]**2+cands[:,1]**2)
    best = cands[zz>zz.max()-1e-3]
    yaws = 2*np.arctan2(best[:,2],best[:,3])
    mid = 0.5*(ref_yaw_range[0]+ref_yaw_range[1])
    return best[np.argmin(np.abs(np.angle(np.exp(1j*(yaws-mid)))))]
print('training yaw mid', np.degrees(0.5*(yaw0.min()+yaw0.max())).round(1))
```