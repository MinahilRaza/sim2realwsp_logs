HYPOTHESIS: The target pot is larger, so handles and rim are 2.8 cm higher and 1.4 cm further out. The policy's approach is largely calibrated to absolute training positions. Its gripper arrives at nearly the same absolute spot as in training (≈5 cm inboard and 2 cm above the new handle), gets caught on the handle/rim, and the policy never triggers closing.

In pot-frame coordinates, failed target episodes park the grip site at out ≈ −5 cm and up ≈ +2 cm relative to the handle bar. Relative to the pot centre, that is almost the same absolute place the training approach passes through at step 20. So the approach ignores most of the handle shift. Joint speeds are low while actions stay at |a| ≈ 0.6–0.7. Since target = q + 0.05a and kp = 50, an action corresponds to a small torque (≤ 2.5 Nm per joint), so I can't yet tell whether this is pushing against contact or dithering. To read the policy's Cartesian intent, I'll build Panda forward kinematics from remembered DH parameters (an assumption, to be checked against the recorded eef_pos). I'll fit only the base pose and the tool offset to the data, a model of the data and not of the policy weights. Small FK error (< 1 mm) would validate the model so I can map actions to commanded eef motion.

```python
from scipy.optimize import least_squares
def dh(a, d, al, th):
    ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
    T = np.zeros(th.shape+(4,4))
    T[...,0,0]=ct; T[...,0,1]=-st; T[...,0,2]=0; T[...,0,3]=a
    T[...,1,0]=st*ca; T[...,1,1]=ct*ca; T[...,1,2]=-sa; T[...,1,3]=-sa*d
    T[...,2,0]=st*sa; T[...,2,1]=ct*sa; T[...,2,2]=ca; T[...,2,3]=ca*d
    T[...,3,3]=1
    return T
A_=[0,0,0,0.0825,-0.0825,0,0.088]; D_=[0.333,0,0.316,0,0.384,0,0]; AL=[0,-np.pi/2,np.pi/2,np.pi/2,-np.pi/2,np.pi/2,np.pi/2]
def fk_local(q, tool):
    T = np.broadcast_to(np.eye(4), q.shape[:-1]+(4,4)).copy()
    for i in range(7):
        T = T @ dh(A_[i], D_[i], AL[i], q[...,i])
    p = T[..., :3, 3] + (T[..., :3, :3] @ np.array([0,0,tool]))
    return p
def fk_world(q, params):
    yaw, bx, by, bz, tool = params
    p = fk_local(q, tool)
    c,s=np.cos(yaw),np.sin(yaw)
    return np.stack([c*p[...,0]-s*p[...,1]+bx, s*p[...,0]+c*p[...,1]+by, p[...,2]+bz],-1)
Oall = tr['obs'].reshape(-1,119)
rng = np.random.default_rng(0); sel = rng.choice(len(Oall), 3000, replace=False)
fkp = {}
for r in [0,1]:
    q = Oall[sel, 19+50*r:26+50*r]; e = Oall[sel, 54+50*r:57+50*r]
    x0 = [np.pi/2 if r==0 else -np.pi/2, 0, -0.56 if r==0 else 0.56, 0.912, 0.2]
    res = least_squares(lambda p: (fk_world(q,p)-e).ravel(), x0)
    fkp[r]=res.x
    err = np.linalg.norm(fk_world(Oall[:,19+50*r:26+50*r],res.x)-Oall[:,54+50*r:57+50*r],axis=-1)
    print(r, res.x.round(4), 'err mm median/max', (np.median(err)*1000).round(2), (err.max()*1000).round(2))
```