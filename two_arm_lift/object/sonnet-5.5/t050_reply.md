HYPOTHESIS: The 1.2x larger target pot raises the handle bar 2.8 cm and the pot rim 2.8 cm, and moves the bar 1.4 cm outward. The policy's configuration-driven, feedforward descent brings the fingers to bar or rim height before the gripper has moved outward, so a finger lands on the outer bar or on the pot rim and the gripper stalls there.

Run 49 validated the building blocks of an offline kinematic check:
- Panda forward kinematics with remembered DH parameters, plus a fitted base yaw and a 0.2035 m grip offset, reproduces the recorded grip-site positions to under 0.4 mm.
- A per-joint second-order tracking model (Δq ≈ 0.7·Δq_prev + 0.045·0.05·a) fits pre-contact motion with R² of 0.82-0.98.

I also re-checked seed 0's stuck positions. Robot1 stalled 8.6 cm inward at +1.8 cm, which is on the enlarged pot's rim (rim is +1.0 cm above the bar centre in target). Robot0 stalled with its outer finger on the outer bar.

Next I'll complete the model's observation map so the policy can be rolled forward closed-loop over the pre-contact approach (about 30 steps):
- eef quaternions via a fitted fixed rotation offset;
- the joint-velocity scale;
- a joint-acceleration proxy;
- finger dynamics.

I'll then validate it by comparing predicted and recorded grip-site paths on training and target episodes. Good agreement on target steps 0-10, before contact, would let me use it to compare candidate edits.

```python
def quat_to_mat_xyzw(q): return quat_to_mat(q)
def mat_to_quat_xyzw(R):
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_matrix(R.reshape(-1,3,3)).as_quat().reshape(R.shape[:-2]+(4,))
def fk_full(q, r, L=0.2035):
    T = np.broadcast_to(np.eye(4), q.shape[:-1]+(4,4)).copy()
    for j in range(7):
        ca,sa = np.cos(DH_al[j]),np.sin(DH_al[j]); ct,st = np.cos(q[...,j]),np.sin(q[...,j])
        M = np.zeros(q.shape[:-1]+(4,4))
        M[...,0,0]=ct; M[...,0,1]=-st; M[...,0,3]=DH_a[j]
        M[...,1,0]=st*ca; M[...,1,1]=ct*ca; M[...,1,2]=-sa; M[...,1,3]=-sa*DH_d[j]
        M[...,2,0]=st*sa; M[...,2,1]=ct*sa; M[...,2,2]=ca; M[...,2,3]=ca*DH_d[j]
        M[...,3,3]=1
        T = T@M
    yaw = np.pi/2 if r==0 else -np.pi/2
    Rz = np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
    base = np.array([0,-0.56 if r==0 else 0.56,0.912])
    Rw = Rz @ T[...,:3,:3]
    p = (T[...,:3,3] + L*T[...,:3,2]) @ Rz.T + base
    return p, Rw
# fit constant rotation offsets C such that R_rec = Rw @ C (Procrustes)
Coff = {}
for r in (0,1):
    q = tr['obs'][:, ::5, 19+50*r:26+50*r].reshape(-1,7)
    _,Rw = fk_full(q,r)
    for nm,sl in [('quat',slice(57+50*r,61+50*r)),('site',slice(61+50*r,65+50*r))]:
        Rr = quat_to_mat(tr['obs'][:, ::5, sl].reshape(-1,4))
        M = np.einsum('nji,njk->ik', Rw, Rr)   # sum Rw^T Rr
        U,S,Vt = np.linalg.svd(M); C = U@Vt
        if np.linalg.det(C)<0: U[:,-1]*=-1; C=U@Vt
        err = np.abs(np.einsum('nij,jk->nik',Rw,C)-Rr).max()
        Coff[(r,nm)] = C; print('robot',r,nm,'max rot-matrix err',err.round(4))
        # quaternion sign convention: check w sign distribution in recorded
        qq = tr['obs'][:, ::5, sl].reshape(-1,4); print('   recorded quat mean', qq.mean(0).round(3), 'w>0 frac', (qq[:,3]>0).mean().round(2))
# joint velocity obs vs finite difference, joint acc obs vs vel difference
for r in (0,1):
    o = tr['obs'][:, :30]
    q = o[...,19+50*r:26+50*r]; v = o[...,40+50*r:47+50*r]; acc = o[...,47+50*r:54+50*r]
    fd = (q[:,1:]-q[:,:-1])*20
    k = (fd*v[:,1:]).sum()/(fd*fd).sum(); print('robot',r,'vel_obs ~ k*fd, k=',k.round(3),'corr',np.corrcoef(fd.ravel(),v[:,1:].ravel())[0,1].round(3))
    dv = (v[:,1:]-v[:,:-1])*20
    ka = (dv*acc[:,1:]).sum()/(dv*dv).sum(); print('   acc_obs ~ k*dv, k=',ka.round(3),'corr',np.corrcoef(dv.ravel(),acc[:,1:].ravel())[0,1].round(3), 'acc sd', acc.std().round(2))
```