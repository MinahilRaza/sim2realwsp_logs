HYPOTHESIS: the target pot is larger (rim and handles 2.8 cm higher, handles 1.4 cm farther out). In failing episodes both grippers hover open about 2-3 cm above the handle bar (eef z ≈ 0.975-0.985, where z ≈ 0.946 is needed). The cause is either physical blocking by the higher rim/handle or the policy choosing not to descend further.

The normalisation shifts are small: pot z +0.2 sd, gripper-to-handle z +1.1 sd. A "pot looks lifted" misreading is therefore less likely than a contact or approach-geometry problem. All failing episodes hover at 0.97-0.985 with the pot not pushed (xy drift ≈ 0). robot0 often shows asymmetric fingers (contact), robot1 mostly does not. To tell "blocked" from "not commanded", I need to know where the commanded joint deltas would move the gripper. I'll build Franka forward kinematics from the standard Panda DH parameters, which are remembered values and therefore assumptions. I'll fit the base pose and grip-site offset to the recorded joint positions and eef positions, and accept the model only if it reproduces eef_pos to within a few mm. Then I can map each action to the commanded Cartesian displacement.

```python
import numpy as np
DH_a=[0,0,0,0.0825,-0.0825,0,0.088]; DH_d=[0.333,0,0.316,0,0.384,0,0]; DH_al=[0,-np.pi/2,np.pi/2,np.pi/2,-np.pi/2,np.pi/2,np.pi/2]
def tf(a,d,al,th):
    ca,sa,ct,st=np.cos(al),np.sin(al),np.cos(th),np.sin(th)
    T=np.zeros(th.shape+(4,4))
    T[...,0,0]=ct; T[...,0,1]=-st; T[...,0,2]=0; T[...,0,3]=a
    T[...,1,0]=st*ca; T[...,1,1]=ct*ca; T[...,1,2]=-sa; T[...,1,3]=-sa*d
    T[...,2,0]=st*sa; T[...,2,1]=ct*sa; T[...,2,2]=ca; T[...,2,3]=ca*d
    T[...,3,3]=1; return T
def fk_flange(q):  # q [...,7] -> 4x4 in robot base frame (link0)
    T=np.broadcast_to(np.eye(4),q.shape[:-1]+(4,4)).copy()
    for j in range(7):
        T=T@tf(DH_a[j],DH_d[j],DH_al[j],q[...,j])
    Tf=np.eye(4); Tf[2,3]=0.107
    return T@Tf
from scipy.optimize import least_squares
def fit_robot(r):
    q = O_tr[:, ::5, 19:26] if r==0 else O_tr[:, ::5, 69:76]
    p = O_tr[:, ::5, 54:57] if r==0 else O_tr[:, ::5, 104:107]
    q=q.reshape(-1,7); p=p.reshape(-1,3)
    T=fk_flange(q)
    def res(th):
        yaw,tx,ty,tz,off=th
        Rz=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
        loc=T[:,:3,3]+T[:,:3,2]*off
        w=loc@Rz.T+np.array([tx,ty,tz])
        return (w-p).ravel()
    best=None
    for y0 in [0,np.pi/2,-np.pi/2,np.pi]:
        s=least_squares(res,[y0,0,-0.56 if r==0 else 0.56,0.912,0.1])
        if best is None or s.cost<best.cost: best=s
    rr=res(best.x).reshape(-1,3)
    print('robot',r,'params',best.x.round(4),'rms err',np.sqrt((rr**2).mean(0)).round(4),'max',np.abs(rr).max().round(4))
    return best.x
P0=fit_robot(0); P1=fit_robot(1)
```