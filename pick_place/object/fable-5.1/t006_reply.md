HYPOTHESIS: The target carton is ~3.7 cm shorter (centre at z 0.862 vs 0.881, same width); the policy descends to nearly the same absolute hand height (~0.92-0.93 m) and closes at the same time as in training, so the grip site is at the lower carton's top edge (0.924) instead of 3 cm below it, and the fingers close on nothing (seed 1: finger qpos → 0.004) or push the carton over (seed 4).

Seed 1 shows this clearly: at step 100 the hand is at 0.923 in the target vs 0.930 in training (only 7 mm lower despite the carton top being 18.5 mm lower), and the fingers close fully on air; seed 4 keeps descending and topples the carton. So the policy's descent depth is mostly tied to absolute hand/joint configuration, not to the observed carton height. Before designing an edit I need to know which inputs set the descent depth and the closing time: I will build a Franka forward-kinematics model (remembered DH parameters, calibrated/verified against the recorded joint_pos → eef_pos data) so that joint-action changes can be read as hand-height changes, and look at the normalisation constants for the candidate inputs (milk z, milk_to_eef z, eef z).

```python
print('obs_mean milk_pos', NORM['obs_mean'][7:10], 'std', np.sqrt(NORM['obs_var'][7:10]))
print('obs_mean milk_to_eef', NORM['obs_mean'][0:3], 'std', np.sqrt(NORM['obs_var'][0:3]))
print('obs_mean eef_pos', NORM['obs_mean'][49:52], 'std', np.sqrt(NORM['obs_var'][49:52]))
print('obs_mean joints', NORM['obs_mean'][14:21], 'std', np.sqrt(NORM['obs_var'][14:21]))
print('eps', NORM['epsilon'], 'clip', NORM['clip_obs'])
# Panda FK (modified DH, remembered); verify against data
def dh(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a],[st*ca, ct*ca, -sa, -sa*d],[st*sa, ct*sa, ca, ca*d],[0,0,0,1]])
PARAMS = [(0,0.333,0),(0,0,-np.pi/2),(0,0.316,np.pi/2),(0.0825,0,np.pi/2),(-0.0825,0.384,-np.pi/2),(0,0,np.pi/2),(0.088,0,np.pi/2)]
def fk(q, tool_z=0.107+0.1034):
    T = np.eye(4)
    for (a,d,al),th in zip(PARAMS, q):
        T = T @ dh(a,d,al,th)
    T = T @ dh(0, tool_z, 0, 0)
    return T
# fit base offset and tool length using a few samples (model of the data)
Q = tr['obs'][:, ::25, 14:21].reshape(-1,7); P = tr['obs'][:, ::25, 49:52].reshape(-1,3)
from scipy.optimize import least_squares
def resid(p):
    base = p[:3]; tz = p[3]
    pred = np.array([fk(q, tz)[:3,3] for q in Q]) + base
    return (pred - P).ravel()
sol = least_squares(resid, x0=np.array([-0.5, 0, 0.9, 0.21]))
print('base offset, tool len:', sol.x, 'rms err (m):', np.sqrt(np.mean(sol.fun**2)), 'max', np.abs(sol.fun).max())
BASE, TOOLZ = sol.x[:3], sol.x[3]
def eef_from_q(q): return fk(q, TOOLZ)[:3,3] + BASE
```