HYPOTHESIS: the target's +1 cm world-x bias (plus 3 mm noise) on the observed pot/handle position makes robot0 believe it is horizontally misaligned, so it stops its descent 1–2 cm above the handle bar and closes on air or hovers; robot1 is less sensitive because the policy's learned response to a lateral error is asymmetric between the arms.

The height traces confirm the mechanism for the no-grasp failures (seeds 7, 33, 36, 37, 43): in training robot0's grip site reaches 0.5–1.3 cm below the handle height before the lift, in the target it stays 1–2 cm above and then rises with robot1's lift attempt. The normalized perturbation is small for the absolute fields (bias 0.09–0.25 std) but larger for the relative gripper-to-handle fields (bias 0.36 std, noise 0.11–0.16 std per axis), so the relative fields are the likely pathway. To translate robot0's joint actions into end-effector displacement directions I will build a Panda forward-kinematics model (standard DH parameters, base pose fitted/verified against the recorded joint positions and grip-site positions; a model of the robot, not of the policy) and check it reproduces eef_pos to mm accuracy. If it does, I can show directly how the bias changes the commanded eef motion (expected: less downward/more lateral motion for robot0 near the handle).

```python
import scipy.optimize as so
def dh_T(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a],[st*ca, ct*ca, -sa, -d*sa],[st*sa, ct*sa, ca, d*ca],[0,0,0,1]])
DH = [(0,0.333,0),(0,0,-np.pi/2),(0,0.316,np.pi/2),(0.0825,0,np.pi/2),(-0.0825,0.384,-np.pi/2),(0,0,np.pi/2),(0.088,0,np.pi/2)]
def panda_fk(q, base_pos, base_yaw, tool):
    T = np.eye(4); T[:3,:3]=rotz(base_yaw); T[:3,3]=base_pos
    for (a,d,al),th in zip(DH,q):
        T = T @ dh_T(a,d,al,th)
    T = T @ dh_T(0,0.107,0,0)  # flange
    return (T @ np.append(tool,1))[:3], T
def fit_robot(rob):
    qsl = slice(19,26) if rob==0 else slice(69,76); esl = slice(54,57) if rob==0 else slice(104,107)
    base = np.array([0,-0.56,0.912]) if rob==0 else np.array([0,0.56,0.912])
    Q = tr['obs'][:, ::25, qsl].reshape(-1,7); E = tr['obs'][:, ::25, esl].reshape(-1,3)
    def resid(p):
        yaw=p[0]; tool=p[1:4]
        return np.concatenate([panda_fk(q, base, yaw, tool)[0]-e for q,e in zip(Q[:400],E[:400])])
    best=None
    for yaw0 in [0, np.pi/2, np.pi, -np.pi/2]:
        r = so.least_squares(resid, x0=[yaw0,0,0,0.1])
        if best is None or r.cost<best.cost: best=r
    res = resid(best.x).reshape(-1,3)
    print(f"robot{rob}: yaw {np.degrees(best.x[0]):.2f} deg, tool {best.x[1:4].round(4)}, rms err {np.sqrt((res**2).sum(1).mean())*1000:.2f} mm, max {np.abs(res).max()*1000:.2f} mm")
    return best.x
fk_params = {rob: fit_robot(rob) for rob in (0,1)}
```