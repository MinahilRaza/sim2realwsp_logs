HYPOTHESIS: in the target the lever ends up off-centre between the fingers (finger 1 pushed to its 0.040 limit while finger 2 closes fully, implying the hand centre is ~2.5 cm off the lever vs ~0.9 cm in training), so the grasp is one-sided and the lever slides out during the pull; the environment change shifts the hand laterally relative to the lever (changed friction/compliance), and the policy's lateral servoing does not correct it.

The two fingers behave very differently: in the target holding phase finger 1 sits at 0.0396 (open limit) and finger 2 at 0.0007 (fully closed), versus 0.024/0.007 in training; interpreting the blocked positions as an object of width w at offset c gives w≈3.1 cm, c≈0.9 cm in training and finger 1 at the limit with c≈2.5 cm in the target — the hand is laterally displaced from the lever. I now test whether the policy's lateral servoing exists: in the pull/holding phase, does a lateral offset of the hand from the handle (component of handle_to_eef along the finger axis, derived from eef_quat) predict subsequent corrective hand motion, in training and in target? If the policy corrects weakly or wrongly, amplifying its lateral-error input pathway is a candidate fix.

```python
from scipy.spatial.transform import Rotation as Rot
def finger_axis(q):  # q = eef_quat (x,y,z,w) robosuite convention
    R=Rot.from_quat(q).as_matrix()
    return R[:,1], R[:,0], R[:,2]   # hand y (finger axis), x, z(approach)
# check convention: during turn phase, finger axis should be roughly horizontal & parallel to door leaf
i=0;t=120
o=O_tg[i,t]
fy,fx,fz=finger_axis(o[52:56])
print("quat",o[52:56].round(3),"hand y axis",fy.round(3),"hand x",fx.round(3),"hand z",fz.round(3))
door_dir=(O_tg[i,0,3:6]-O_tg[i,0,0:3]); door_dir[2]=0; door_dir/=np.linalg.norm(door_dir)
print("door in-plane dir (door->handle)",door_dir.round(3))
# offset along finger axis per phase, and its evolution
def lateral(O):
    out=np.zeros(O.shape[:2])
    for e in range(O.shape[0]):
        for t in range(0,500):
            R=Rot.from_quat(O[e,t,52:56]).as_matrix()
            out[e,t]=R[:,1]@O[e,t,10:13]   # handle-eef along hand y
    return out
LAT_tr=lateral(tr['obs'][:20]); LAT_tg=lateral(tg['obs'])
for lab_,L_,O in [('train',LAT_tr,tr['obs'][:20]),('target',LAT_tg,tg['obs'])]:
    hz=O[:,:,6]; hq=O[:,:,13]
    for name,m in [('turn',(np.abs(hq)>0.3)&(np.abs(hq)<1.3)),('pull',(hz>0.05)&(hz<0.3)),('open',hz>0.3)]:
        print(lab_,name,"lateral offset mean %.4f std %.4f"%(L_[m].mean(),L_[m].std()))
```