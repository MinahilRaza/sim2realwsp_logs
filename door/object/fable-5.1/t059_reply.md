HYPOTHESIS: The target handle resists turning (lag at contact, slow constant-speed return → a stiff, heavily damped handle joint); pushing it makes the lever's reaction force shove the compliant eef toward the robot and below the lever (the drift is proportional to the push in the target, ≈0 in training), and the policy's push is further gated by the spurious finger-opening cue, so the eef slides off at ≈0.9 rad before the latch releases.

The drift regression shows pushing causes the slide (ddy −0.25 cm/10 steps for push 0.5–1.5 vs +0.04 in training), so restoring the push alone may not keep the eef on the lever; the policy must also hold the eef against the door (−y) while pressing down, or let the fingers catch the lever. To decide between those, I need the gripper's orientation during the turn (which world axis the fingers close along, and where the fingers point), computed from eef_quat in training and target turn states; and a local Jacobian estimate from free-motion steps near the handle to know which joint-space direction moves the eef toward the door (−y) at the turning configuration. If the fingers close along world z (one finger under the lever), keeping them open is itself the anti-slide mechanism; otherwise I will consider adding a near-handle −y pressing component through the phase-selective units.

```python
from scipy.spatial.transform import Rotation as R
def rotmats(q):  # robosuite quats are (x,y,z,w)
    return R.from_quat(q).as_matrix()
for name,O,m in (('TR',Otr,mtr),('TG',Otg,mtg)):
    q=O[m][:,52:56]; Rm=rotmats(q)
    # columns: local x,y,z axes in world frame
    ax=Rm.mean(0)
    print(name,'turn-phase mean eef axes (world):\n  local x ->',ax[:,0].round(2),'\n  local y ->',ax[:,1].round(2),'\n  local z ->',ax[:,2].round(2))
    q2=O[m][:,56:60]; print(name,'eef_quat_site local z ->', rotmats(q2).mean(0)[:,2].round(2), ' local y ->', rotmats(q2).mean(0)[:,1].round(2))
# approach-phase (free motion) near the handle: Jacobian fit eef_vel ~ joint_vel
rows=[]
for e in range(100):
    m=np.where(ph_tr['approach'][e] & (D_tr[e]<0.15))[0]; m=m[(m<499)&(m>5)]
    jv=Otr[e,m,35:42]; ev=(Otr[e,m+1,49:52]-Otr[e,m,49:52])/0.05; rows.append((jv,ev))
JV=np.concatenate([r[0] for r in rows]); EV=np.concatenate([r[1] for r in rows])
Jf,_,_,_=np.linalg.lstsq(JV,EV,rcond=None)
print('approach-near Jacobian fit R2:', (1-((EV-JV@Jf)**2).sum(0)/((EV-EV.mean(0))**2).sum(0)).round(2), 'n',len(JV))
J=Jf.T   # (3,7): eef_vel = J @ joint_vel
print('J (m per rad) rows x,y,z:\n', J.round(3))
for target in ([0,-1,0],[0,0,-1],[0,-1,-1]):
    dq=np.linalg.pinv(J)@np.array(target); print('joint dir for eef', target, ':', (dq/np.linalg.norm(dq)).round(2), ' cos with push_dir %.2f'%(dq@push_dir/np.linalg.norm(dq)))
print('eef motion of push_dir:', (J@push_dir).round(3))
```