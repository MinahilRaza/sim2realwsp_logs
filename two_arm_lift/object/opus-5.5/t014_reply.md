HYPOTHESIS: The target pot's body is larger (centre +1.4 cm, handles/rim +2.8 cm and 1.4 cm further out). The policy's mostly absolute approach jams the open grippers on the handle loop, and its absolute hold height leaves the taller pot's bottom marginal at 10 cm.

The observation semantics are now clearer. joint_vel ≈ (q_t − q_{t−1})·20 (corr 0.99), and joint_acc ≈ the difference of joint_vel (corr 0.92). The finger joints respond smoothly to the gripper command. The eef_quat_site observation flips sign between steps: robosuite's mat2quat normalises w ≥ 0 and w is near 0. To roll the policy closed-loop through the free-space approach, the remaining missing piece is orientation. I'll fit constant rotation offsets so that my FK rotation reproduces both recorded quaternions, using robosuite's eigen-decomposition mat2quat convention (from memory, to be checked) for the site quaternion and testing a sign convention for eef_quat. Agreement within ~1e-3 on all training samples would confirm it.

```python
def quat2mat_xyzw(qq):
    x,y,z,w = qq[...,0],qq[...,1],qq[...,2],qq[...,3]
    R = np.stack([np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],-1),
                  np.stack([2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],-1),
                  np.stack([2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],-1)],-2)
    return R
def mat2quat_rs(M):  # robosuite convention (eigh), returns xyzw with w>=0
    M = M.reshape(-1,3,3); out = np.zeros((len(M),4))
    for i,m in enumerate(M):
        m00,m01,m02=m[0];m10,m11,m12=m[1];m20,m21,m22=m[2]
        K = np.array([[m00-m11-m22,0,0,0],[m01+m10,m11-m00-m22,0,0],[m02+m20,m12+m21,m22-m00-m11,0],[m21-m12,m02-m20,m10-m01,m00+m11+m22]])/3.0
        w_, V = np.linalg.eigh(K); q1 = V[[3,0,1,2], np.argmax(w_)]
        if q1[0] < 0: q1 = -q1
        out[i] = q1[[1,2,3,0]]
    return out
sel2 = sel[:1500]
Roff = {}
for r in [0,1]:
    q_ = Oall[sel2, 19+50*r:26+50*r]; _, Rf = fk_full(q_, fkp[r])
    for nm, sl in [('eef_quat', slice(57+50*r, 61+50*r)), ('site', slice(61+50*r, 65+50*r))]:
        Rrec = quat2mat_xyzw(Oall[sel2, sl])
        Mx = (np.swapaxes(Rf,-1,-2) @ Rrec).sum(0)  # Procrustes for R_off: Rrec = Rf @ Roff
        U,_,Vt = np.linalg.svd(Mx); Ro_ = U@Vt
        if np.linalg.det(Ro_)<0: U[:,-1]*=-1; Ro_=U@Vt
        Roff[(r,nm)] = Ro_
        Rp = Rf @ Ro_
        qp = mat2quat_rs(Rp); qrec = Oall[sel2, sl]
        err_rs = np.abs(qp-qrec).max(1); err_any = np.minimum(np.abs(qp-qrec).max(1), np.abs(qp+qrec).max(1))
        print(r, nm, 'Roff', Ro_.round(3).tolist(), 'max err rs-sign', np.percentile(err_rs,[50,99,100]).round(4), 'up-to-sign', np.percentile(err_any,[50,99,100]).round(4))
```