HYPOTHESIS: The target pot is ~20% larger. Its handles sit 1.4 cm further out and 2.8 cm higher, and the policy aims for roughly the training absolute grasp location, so its fingers wedge on the rim and inner side of the handle loop and never close. When it does lift, it holds the handles at the training absolute height, which leaves the bottom only ~11.5 cm up (versus 14 cm in training), a marginal success.

Run 42 shows the target hold is only slightly stronger than in training (shoulder a[1] -0.24 vs -0.15, a[9] -0.36 vs -0.18), not saturated. So the arms have headroom, and the lower bottom comes mainly from geometry: the same absolute handle height (~1.05 m) with a larger handle-to-bottom distance (15.8 vs 13 cm). Both failure modes are therefore consistent with one cause: the policy's set-points are effectively fixed in its own proprioceptive/absolute frame. To edit the right pathway I need a causal map of which inputs drive the approach command:
- the handle position ("goal"),
- the robot's own state (eef_pos + joints + g2h, perturbed consistently),
- the pot position.

For that I first rebuild the FK model (Craig DH, verified before to 0.04 mm) and a numerical Jacobian, so that I can perturb the robot state consistently and convert actions into Cartesian eef commands.

```python
DH_a = np.array([0,0,0,0.0825,-0.0825,0,0.088]); DH_d = np.array([0.333,0,0.316,0,0.384,0,0])
DH_al = np.array([0,-np.pi/2,np.pi/2,np.pi/2,-np.pi/2,np.pi/2,np.pi/2])
BASE = {0:(np.array([0,-0.56,0.912]), np.pi/2), 1:(np.array([0,0.56,0.912]), -np.pi/2)}
TOOL = 0.2035
def fk(q, r):
    q = np.atleast_2d(q); n = len(q)
    bp, yaw = BASE[r]
    T = np.tile(np.eye(4), (n,1,1)); c,s = np.cos(yaw), np.sin(yaw)
    T[:, :3,:3] = np.array([[c,-s,0],[s,c,0],[0,0,1]]); T[:, :3,3] = bp
    for i in range(7):
        ca, sa = np.cos(DH_al[i]), np.sin(DH_al[i]); ct, st = np.cos(q[:,i]), np.sin(q[:,i])
        A = np.zeros((n,4,4)); A[:,3,3]=1
        A[:,0,0]=ct; A[:,0,1]=-st; A[:,0,3]=DH_a[i]
        A[:,1,0]=st*ca; A[:,1,1]=ct*ca; A[:,1,2]=-sa; A[:,1,3]=-sa*DH_d[i]
        A[:,2,0]=st*sa; A[:,2,1]=ct*sa; A[:,2,2]=ca; A[:,2,3]=ca*DH_d[i]
        T = T @ A
    p = T[:, :3,3] + TOOL*T[:, :3,2]
    return p, T[:, :3,:3]
def jac6(q, r, h=1e-5):
    q = np.atleast_2d(q); p0, R0 = fk(q, r); J = np.zeros((len(q),6,7))
    for j in range(7):
        dq = q.copy(); dq[:,j] += h; p1, R1 = fk(dq, r)
        J[:,:3,j] = (p1-p0)/h
        dR = R1 @ np.transpose(R0,(0,2,1))
        J[:,3:,j] = np.stack([dR[:,2,1]-dR[:,1,2], dR[:,0,2]-dR[:,2,0], dR[:,1,0]-dR[:,0,1]],-1)/(2*h)
    return J
for r in (0,1):
    q = Otr[:, :, sl('robot%d_joint_pos'%r)].reshape(-1,7)[::50]
    e = Otr[:, :, sl('robot%d_eef_pos'%r)].reshape(-1,3)[::50]
    err = np.linalg.norm(fk(q,r)[0]-e, axis=1)
    print("robot", r, "FK err median/max mm", np.median(err)*1000, err.max()*1000)
# realized vs commanded joint motion during free approach (steps 0-15): fraction of commanded
q = Otg[:, :, 19:26]; dq_real = q[:,1:]-q[:,:-1]; dq_cmd = 0.05*Atg[:,:-1,0:7]
sel = slice(0,15)
print("approach realized/commanded dq ratio (reg slope) per joint r0:",
      np.round([np.polyfit(dq_cmd[:,sel,j].ravel(), dq_real[:,sel,j].ravel(),1)[0] for j in range(7)],2))
```