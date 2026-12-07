HYPOTHESIS: The failures in the larger-cube target come from (A) too little lateral clearance combined with a weak y-correction, and (B) the hold sagging under extra weight. But scaling the g2c y input is invasive. At m=2 the approach joint actions change by about 0.6 (mean |Δa| on joint 2), and the a_grip shift reaches +0.2 exactly where gy is positive, which flips the gripper sign in 5–7% of late-approach steps.

So the input-scaling fix is not safe as it stands. Before choosing any y-gain edit, I need a trustworthy kinematic map from joint actions to eef motion. My linear fit was weak for y (R² 0.49). I will build the Panda forward kinematics from the standard DH parameters, which I remember and treat as an assumption. I will calibrate only the base offset and tool length against the recorded eef_pos. If the FK reproduces eef_pos to a millimetre, that confirms the assumption, and I can compute the true J(q) per step. With it I can state exactly what eef velocity each candidate edit commands.

```python
from scipy.optimize import least_squares
def fk_panda(q, params):
    # q: (N,7). params: bx,by,bz,L ; returns (N,3) tool position in world
    a  = [0,0,0,0.0825,-0.0825,0,0.088]; al=[0,-np.pi/2,np.pi/2,np.pi/2,-np.pi/2,np.pi/2,np.pi/2]; d=[0.333,0,0.316,0,0.384,0,0]
    N=q.shape[0]; T=np.tile(np.eye(4),(N,1,1))
    def mk(alpha,aa,theta,dd):
        ca,sa=np.cos(alpha),np.sin(alpha); ct,st=np.cos(theta),np.sin(theta)
        M=np.zeros((len(theta),4,4)); 
        M[:,0,0]=ct; M[:,0,1]=-st; M[:,0,2]=0; M[:,0,3]=aa
        M[:,1,0]=st*ca; M[:,1,1]=ct*ca; M[:,1,2]=-sa; M[:,1,3]=-sa*dd
        M[:,2,0]=st*sa; M[:,2,1]=ct*sa; M[:,2,2]=ca; M[:,2,3]=ca*dd
        M[:,3,3]=1; return M
    for i in range(7):
        T = T@mk(al[i],a[i],q[:,i],np.full(N,d[i]))
    T = T@mk(0,0,np.zeros(N),np.full(N,0.107+params[3]))
    return T[:,:3,3]+np.array(params[:3]), T
rng=np.random.default_rng(0)
Oall_flat = np.concatenate([Otr,Otg]).reshape(-1,60)
idx = rng.choice(len(Oall_flat), 4000, replace=False)
Q = Oall_flat[idx,10:17]; E = Oall_flat[idx,45:48]
def resid(p): return (fk_panda(Q,p)[0]-E).ravel()
sol = least_squares(resid, x0=[-0.56,0,0.912,0.1034])
print('params', np.round(sol.x,4), 'rms resid (mm)', 1000*np.sqrt((sol.fun**2).mean()), 'max', 1000*np.abs(sol.fun).max())
FKP = sol.x
```