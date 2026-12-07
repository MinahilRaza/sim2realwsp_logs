HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor), and the policy clamps its fingers about 5-6 cm above the reported carton centre, as learned on the 16.2 cm carton (training clamp dz median 0.054). On the 12.4 cm carton only clamps about 3 cm above the centre (≥2.5 cm below the top) hold. Higher clamps pinch the tapered top, miss, or slip.

The clamp analysis separates the target outcomes cleanly. Every target first clamp at dz 0.028-0.043 succeeded (seeds 0, 2, 3, 7, 8, 10, finger width 0.038-0.057 = body grip). Every first clamp at dz 0.050-0.065 failed with narrow finger widths (seeds 1, 15, 25, 35, 37: 0.018-0.041). Clamps at dz ≥ 0.068 close on air and lead to a re-grasp attempt that sometimes works. In training, clamps sit at dz 0.047-0.069, i.e. ~2.7 cm below a top that is 8.1 cm above the centre, and 96% succeed for dz in 0.045-0.06. So the target needs the policy to clamp ~1.9 cm lower relative to the reported centre. To understand what the policy uses to set its descent and clamp height, I'll build a Panda forward-kinematics model (remembered DH parameters, treated as an assumption and validated against the recorded eef_pos). That lets me convert joint-target actions into intended Cartesian hand motion for counterfactual tests.

```python
def panda_fk(q, flange_extra=0.0):
    # Craig-convention DH for Franka Panda (remembered values; validate against data)
    a  = [0,0,0,0.0825,-0.0825,0,0.088,0]
    d  = [0.333,0,0.316,0,0.384,0,0,0.107]
    al = [0,-np.pi/2,np.pi/2,np.pi/2,-np.pi/2,np.pi/2,np.pi/2,0]
    N = q.shape[0]
    T = np.tile(np.eye(4),(N,1,1))
    qs = np.concatenate([q, np.zeros((N,1))],1)
    for i in range(8):
        ca,sa = np.cos(al[i]),np.sin(al[i]); ct,st=np.cos(qs[:,i]),np.sin(qs[:,i])
        A = np.zeros((N,4,4))
        A[:,0,0]=ct; A[:,0,1]=-st; A[:,0,2]=0; A[:,0,3]=a[i]
        A[:,1,0]=st*ca; A[:,1,1]=ct*ca; A[:,1,2]=-sa; A[:,1,3]=-sa*d[i]
        A[:,2,0]=st*sa; A[:,2,1]=ct*sa; A[:,2,2]=ca; A[:,2,3]=ca*d[i]
        A[:,3,3]=1
        T = T@A
    return T
Q = otr[:, :, O['joint_pos']].reshape(-1,7); E = otr[:,:,O['eef_pos']].reshape(-1,3)
Tf = panda_fk(Q)
# grip site = flange pos + L * flange z-axis + base offset; fit L and base offset (3) by linear least squares (model of data, not policy weights)
A = np.concatenate([Tf[:,:3,2], np.tile(np.eye(3),(len(Q),1,1)).reshape(len(Q),3,3).transpose(0,1,2)],axis=2)  # (N,3,4)
Amat = A.reshape(-1,4); y = (E - Tf[:,:3,3]).reshape(-1)
sol,_,_,_ = np.linalg.lstsq(Amat, y, rcond=None)
L, base = sol[0], sol[1:]
pred = Tf[:,:3,3] + L*Tf[:,:3,2] + base
print('L',L.round(4),'base',base.round(4),'max err', np.abs(pred-E).max().round(5), 'rms', np.sqrt(((pred-E)**2).mean()).round(6))
```