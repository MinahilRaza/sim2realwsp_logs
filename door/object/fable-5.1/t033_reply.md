HYPOTHESIS: in the training environment the lever sits between the fingers and physically blocks them from closing (so the policy's balanced open/close commands leave the fingers wide, with finger 2 pressed in as the "hooked" signal), whereas in the target the hand contacts the spring-loaded lever ~1.4 cm further along the lever and the fingers never enclose it, so the same balanced commands slowly close them; the closing fingers are misread by the policy as the grasp/pull phase and it backs off before the handle reaches 1.57 rad.

The gripper model (sign-incremental target, lagged tracking) predicts the target finger closure well (e.g. ep3 recorded 0.034/0.026/0.020/0.015 vs model 0.028/0.020/0.014/0.010), but in training it predicts closure that does not happen (ep2 model 0.000 by step 180 vs recorded 0.035-0.040): the training fingers are physically blocked, the target fingers are free. To learn along which axis the fingers close and what blocks them, I will regress the blocked finger-2 position in the training turn on the hand-to-handle offsets (x, y, z); the offset direction that predicts finger 2's position is the fingers' opening axis and tells me what the lever contacts.

```python
m=turn_mask(o_tr)&(o_tr[:,:,13]>0.2)&(o_tr[:,:,13]<1.2)
X=o_tr[m]; f1=X[:,60]; f2=X[:,61]; off=-X[:,10:13]  # eef-handle
A=np.c_[off, np.ones(len(off))]
for nm,y in [('f1',f1),('f2',f2),('gap f1-f2',f1-f2)]:
    c=lstsq(A,y,rcond=None)[0]; pred=A@c; r2=1-((y-pred)**2).sum()/((y-y.mean())**2).sum()
    print(f"{nm}: coef on eef-handle x,y,z = {c[:3].round(3)}, intercept {c[3]:.4f}, R2 {r2:.3f}; corr with x,y,z:", [np.corrcoef(off[:,i],y)[0,1].round(2) for i in range(3)])
# also: eef_quat during turn (hand orientation) and the hand's local y axis in world? use eef_quat (x,y,z,w) -> rotation matrix
from scipy.spatial.transform import Rotation as R
q=X[:,52:56]; Rm=R.from_quat(q).as_matrix()  # assumes xyzw
print("hand axes (world) mean during training turn: x-axis", Rm[:,:,0].mean(0).round(2), " y-axis", Rm[:,:,1].mean(0).round(2), " z-axis", Rm[:,:,2].mean(0).round(2))
q0=o_tr[0,0,52:56]; print("step0 hand z-axis:", R.from_quat(q0).as_matrix()[:,2].round(2), " y-axis", R.from_quat(q0).as_matrix()[:,1].round(2))
```