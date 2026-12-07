HYPOTHESIS: the cube is roughly three times heavier in the target environment (payload load on joint 1 about +0.07 action units against +0.022 in training); the policy's own hold feedback does not carry that extra weight, so held cubes settle or sink lower (the episode 6 stall is the policy balancing the heavy cube 1 cm above the table), and marginal grasps that a light cube survives are lost.

The last run settles the episode 6 stall: the inferred load there (+0.068 on joint 1, -0.039 on joint 3, -0.038 on joint 5) is the same as in a normal target hold (+0.069, -0.045, -0.023), and the policy's mean actions (-0.079, +0.018, +0.046) just balance it. So nothing is jammed; the policy is carrying the heavy cube in static balance at too low a height, and with the training weight (load +0.022) the same policy output would have a net upward drive. Episode 16 is different: the load there is strongly negative on joints 1 and 3 (-0.19), so the arm is pressing down on a tilted cube. The key missing piece is the size of the policy's restoring response: how much its cycle-averaged lift action changes when gripper and cube together are displaced vertically. I will fit a kinematic data model (gripper position as a function of joint angles, fitted to the recorded data, not to the policy), use it to build physically consistent "everything 5 mm lower/higher" versions of recorded held states, and run forward passes. If the response is weak (a few hundredths of an action unit per centimetre), an extra load of 0.05 explains centimetre-scale sag and a payload feed-forward on the lifting joints is the natural repair; a strong response would mean the sag has another cause.

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# Kinematic data model: eef_pos = g(joint_pos); fitted on recorded data (model of the data, not of the policy)
allO = np.concatenate([To.reshape(-1, 60), Go.reshape(-1, 60)], axis=0)
near = allO[:, 47] < 0.93
Q = allO[near][:, 10:17]; P = allO[near][:, 45:48]
rng = np.random.RandomState(0)
idx = rng.permutation(len(Q))
ntr = int(0.8 * len(Q))
poly = PolynomialFeatures(degree=3, include_bias=True)
Xtr = poly.fit_transform(Q[idx[:ntr]]); Xte = poly.transform(Q[idx[ntr:]])
kin = LinearRegression(fit_intercept=False).fit(Xtr, P[idx[:ntr]])
err = np.abs(kin.predict(Xte) - P[idx[ntr:]])
print('kinematic model: held-out abs error mm: mean', err.mean(axis=0) * 1000, 'max', err.max(axis=0) * 1000)

def fk(q):
    return kin.predict(poly.transform(np.atleast_2d(q)))

def jac(q, eps=1e-4):
    J = np.zeros((3, 7))
    for j in range(7):
        dq = np.zeros(7); dq[j] = eps
        J[:, j] = (fk(q + dq) - fk(q - dq))[0] / (2 * eps)
    return J

q_hold = To[1, 300, 10:17]
J = jac(q_hold)
print('Jacobian d(eef xyz)/dq at a hold configuration (m/rad):\n', J)

def shift_height(obs, dz, move_cube=True):
    """Return observations displaced vertically by dz (m) using joints 1,3,5, consistent in joint pos/cos/sin, eef z, cube z."""
    out = obs.copy()
    for i in range(len(obs)):
        q = obs[i, 10:17]
        Jf = jac(q)[:, [1, 3, 5]]
        # keep x fixed, move z by dz; ignore y (these joints barely move y)
        A_ = Jf[[0, 2], :]
        dq = np.linalg.pinv(A_) @ np.array([0.0, dz])
        qn = q.copy(); qn[[1, 3, 5]] += dq
        out[i, 10:17] = qn
        out[i, 17:24] = np.cos(qn); out[i, 24:31] = np.sin(qn)
        dp = (fk(qn) - fk(q))[0]
        out[i, 45:48] = obs[i, 45:48] + dp
        if move_cube:
            out[i, 0:3] = obs[i, 0:3] + dp
        else:
            out[i, 7:10] = obs[i, 7:10] - dp
    return out

W = {n: load_original(n) for n in NAMES}
def act_raw(Wd, obs):
    return policy_forward(Wd, obs)[5]

# sample of held states: steady hold (steps 200-499), train and target
def sample_held(O, n, seed):
    m = held_mask(O) & (O[..., 2] > 0.84)
    m[:, :200] = False
    ii = np.argwhere(m)
    r = np.random.RandomState(seed).choice(len(ii), size=min(n, len(ii)), replace=False)
    return O[ii[r, 0], ii[r, 1]]

ST, SG = sample_held(To, 600, 1), sample_held(Go, 600, 2)
print('check policy_forward reproduces recorded actions (target): max abs diff', np.abs(np.clip(act_raw(W, Go[:, :, :].reshape(-1, 60)), -1, 1) - Ga.reshape(-1, 8)).max())
for name, S in [('train held', ST), ('target held', SG)]:
    base = np.clip(act_raw(W, S), -1, 1).mean(axis=0)
    print(f'\n{name}: mean action at recorded states      a1 {base[1]:+.4f} a3 {base[3]:+.4f} a5 {base[5]:+.4f} a7 {base[7]:+.3f}')
    for dz in [-0.010, -0.005, -0.002, 0.002, 0.005, 0.010]:
        a = np.clip(act_raw(W, shift_height(S, dz, True)), -1, 1).mean(axis=0)
        print(f'  gripper+cube shifted {dz*1000:+5.1f} mm: a1 {a[1]:+.4f} a3 {a[3]:+.4f} a5 {a[5]:+.4f} a7 {a[7]:+.3f} | change a1 {a[1]-base[1]:+.4f} a3 {a[3]-base[3]:+.4f} a5 {a[5]-base[5]:+.4f}')
```