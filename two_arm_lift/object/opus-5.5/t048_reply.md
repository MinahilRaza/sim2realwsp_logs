HYPOTHESIS: The target pot is ~20% larger, so its wall/rim sit 1.4 cm further out and 2.8 cm higher relative to the robots. The policy follows its training absolute approach path, and because the handles start only ~5 cm below the gripper (instead of 8 cm), it reaches rim height ~3 cm further inward than in training. Its inner finger lands on the rim and the gripper never closes. Height at grasp is regulated mostly physically (contact), not by policy feedback.

Run 47 shows that the initial height noise passes straight through the descent until t≈15 (slope 0.95), and is only partly corrected by grasp time (slope 0.2). The policy's own local vertical feedback is ≈0, so the correction comes from contact. What decides success is therefore where the eef is radially when it descends past rim height: training crosses at out ≈ −1 to −3 cm from the bar, target at ≈ −5 cm (rim jam).

To compare fixes offline I need a free-space surrogate of the approach, as I apparently had in run 40. This is a data-fitted linear model of each joint's response to the commanded offset, plus FK, used for closed-loop forward passes of the policy before contact. This run fits and validates it:
- joint dynamics from (velocity, action),
- the joint_acc convention,
- the eef_quat mapping from FK,
- the gripper finger dynamics.

```python
dt = 0.05
# 1) joint dynamics model: dq_{t+1} = q_{t+1}-q_t and v_{t+1}, as linear in v_t, u_t=0.05 a_t, u_{t-1}
def fit_joint_model(O, A, r, t0=1, t1=12):
    jp = cs[r][0]; jv = sl('robot%d_joint_vel'%r)
    q = O[:, :, jp]; v = O[:, :, jv]; u = 0.05*A[:, :, 8*r:8*r+7]
    M = {}
    for j in range(7):
        X = np.stack([v[:, t0:t1, j].ravel(), u[:, t0:t1, j].ravel(), u[:, t0-1:t1-1, j].ravel()], 1)
        y1 = (q[:, t0+1:t1+1, j]-q[:, t0:t1, j]).ravel(); y2 = v[:, t0+1:t1+1, j].ravel()
        c1 = np.linalg.lstsq(X, y1, rcond=None)[0]; c2 = np.linalg.lstsq(X, y2, rcond=None)[0]
        r1 = 1-np.var(y1-X@c1)/np.var(y1); r2 = 1-np.var(y2-X@c2)/np.var(y2)
        M[j] = (c1, c2, r1, r2)
    return M
JM = {r: fit_joint_model(Otr, Atr, r) for r in (0,1)}
for r in (0,1):
    print("robot", r, " dq coef [v,u,u_prev] / R2 ; v coef / R2")
    for j in range(7):
        c1,c2,r1,r2 = JM[r][j]; print("  j",j, np.round(c1,3), round(r1,3), "|", np.round(c2,2), round(r2,3))
# compare with analytic critically damped kp=50 model (unit mass, mass-matrix decoupled)
w = np.sqrt(50); from scipy.linalg import expm
Ac = np.array([[0,1],[-50,-2*w]]); Bc = np.array([[0],[50]])
Ad = expm(Ac*dt); Bd = np.linalg.solve(Ac, (Ad-np.eye(2))@Bc)
print("analytic: dq = %.3f v + %.3f u ; v' = %.3f v + %.2f u" % (Ad[0,1], Bd[0,0], Ad[1,1], Bd[1,0]))
# 2) joint acc convention
jv = sl('robot0_joint_vel'); ja = sl('robot0_joint_acc')
v = Otr[:, :, jv]; acc = Otr[:, :, ja]
print("acc vs (v_t - v_{t-1})/dt corr", np.corrcoef(acc[:, 2:20].ravel(), ((v[:,2:20]-v[:,1:19])/dt).ravel())[0,1].round(3),
      " ratio", np.round(np.median(acc[:,2:20].ravel()/(((v[:,2:20]-v[:,1:19])/dt).ravel()+1e-9)),3), " acc range", np.round(np.percentile(acc[:,2:20],[5,95]),2))
# 3) eef quat vs FK rotation
from scipy.spatial.transform import Rotation as Rot
for r in (0,1):
    q = Otr[:, 0:30:5, cs[r][0]].reshape(-1,7); Rf = fk(q, r)[1]
    for fld in ('eef_quat','eef_quat_site'):
        qq = Otr[:, 0:30:5, sl('robot%d_%s'%(r,fld))].reshape(-1,4)
        Ro = Rot.from_quat(qq).as_matrix()
        off = np.einsum('nji,njk->nik', Rf, Ro)  # Rf^T Ro
        print(r, fld, "offset R (median)", np.round(np.median(off,0),3).tolist(), " spread", np.round(np.std(off,0).max(),4))
# 4) gripper qpos dynamics
g = Otr[:, :, sl('robot0_gripper_qpos')]; ga = Atr[:, :, 7]
print("gripper qpos range", np.round(np.percentile(g[...,0],[1,50,99]),4), np.round(np.percentile(g[...,1],[1,50,99]),4))
```