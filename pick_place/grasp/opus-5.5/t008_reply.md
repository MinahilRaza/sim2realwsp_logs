HYPOTHESIS: The target gripper ramps about 3x slower, so contact comes ~15-20 steps after the close command instead of ~5. The policy's lift/carry arm motion is only weakly gated by gripper state and starts before the fingers close, knocking the carton over.

The counterfactual shows the arm output does depend on the gripper inputs: at step 78, "open fingers" turns joint-0's action from -0.07 to +0.95, and qvel=0 does the same. But most outputs are saturated at ±1, so raw per-joint numbers are hard to read. I need to see the intended motion in Cartesian terms (lift up, move toward +y), so I'll build a Panda forward-kinematics model. I'm using the standard Panda DH parameters from memory as an assumption, and I'll fit the unknown base offset and grip-site offset against recorded eef_pos. If the fitted model reproduces eef_pos to within a few mm across all data, I can trust it for interpreting actions (Δq = 0.05·a → Δx = J·Δq).

```python
from scipy.optimize import least_squares
DH = np.array([[0,0.333,0],[0,0,-np.pi/2],[0,0.316,np.pi/2],[0.0825,0,np.pi/2],[-0.0825,0.384,-np.pi/2],[0,0,np.pi/2],[0.088,0,np.pi/2]])
def fk_batch(q, tool=np.array([0,0,0.107+0.1034]), base=np.zeros(3)):
    # q: (N,7) -> pos (N,3), R (N,3,3)
    N=q.shape[0]
    T=np.tile(np.eye(4),(N,1,1))
    for i in range(7):
        a,d,al=DH[i]
        ca,sa=np.cos(al),np.sin(al)
        ct,st=np.cos(q[:,i]),np.sin(q[:,i])
        A=np.zeros((N,4,4))
        A[:,0,0]=ct; A[:,0,1]=-st; A[:,0,2]=0; A[:,0,3]=a
        A[:,1,0]=st*ca; A[:,1,1]=ct*ca; A[:,1,2]=-sa; A[:,1,3]=-sa*d
        A[:,2,0]=st*sa; A[:,2,1]=ct*sa; A[:,2,2]=ca; A[:,2,3]=ca*d
        A[:,3,3]=1
        T=T@A
    pos = T[:,:3,3] + np.einsum('nij,j->ni',T[:,:3,:3],tool) + base
    return pos, T[:,:3,:3]
Q = O_tr[:,:,14:21].reshape(-1,7); X = O_tr[:,:,49:52].reshape(-1,3)
rng=np.random.default_rng(0); sel=rng.choice(len(Q),5000,replace=False)
def res(p):
    pos,_=fk_batch(Q[sel],tool=p[3:6],base=p[:3]); return (pos-X[sel]).ravel()
sol=least_squares(res, np.r_[-0.5,0,0.9,0,0,0.21])
print(sol.x.round(4), 'rms', np.sqrt(np.mean(sol.fun**2)))
pos,_=fk_batch(Q,tool=sol.x[3:6],base=sol.x[:3]); err=np.linalg.norm(pos-X,axis=1)
print('all train err median/max', np.median(err), err.max())
Qg=O_tg[:,:,14:21].reshape(-1,7); Xg=O_tg[:,:,49:52].reshape(-1,3)
posg,_=fk_batch(Qg,tool=sol.x[3:6],base=sol.x[:3]); print('target err max', np.linalg.norm(posg-Xg,axis=1).max())
BASE, TOOL = sol.x[:3], sol.x[3:6]
```