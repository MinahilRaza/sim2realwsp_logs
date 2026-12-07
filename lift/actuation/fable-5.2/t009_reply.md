HYPOTHESIS: The 2-step action delay (with the softer, about kp 25, controller) turns the policy's lateral and wrist position loops (joints 0, 2, 4, 5, 6) into a slow limit cycle with a period of about 10 to 14 steps; the gripper command rides on that oscillation and crosses zero early, so the fingers close 1 to 2 cm too high and the cube is pinched near its top, slips, or hangs below the success height.

The spectra settle the question. In the last 48 steps before the close, the slow-band (period 5 to 16 steps) action amplitude on joints 0, 2, 4, 5, 6 is 0.39, 0.94, 0.56, 0.41, 0.50 in the target against 0.01 to 0.03 in training, with dominant periods of 10 to 14 steps, while the step-to-step chatter that training shows is nearly gone in the target; the hold phase shows the same shift. The traces show the gripper command swinging by about 0.5 in step with joint 2's velocity and turning positive at a crest, whereas in training it ramps smoothly at 0.03 to 0.04 per step. A delay of 2 steps is 50 to 70 degrees of phase lag at these periods, which is what removes the margin. The natural repair is to make the network act on where the arm will be when its command takes effect: add to the first layer a velocity-driven lead so that position-like inputs are read as position plus velocity times the delay. To build that and to check it I need three data models: the per-joint velocity and acceleration response (to see what joint_acc tells the network), the map from joint motion to end-effector position and orientation observations, and how well a constant-velocity extrapolation predicts the observation two steps later. If extrapolation with a horizon near 0.1 s explains most of the two-step change in the recorded target data, the lead edit is well founded.

```python
import numpy as np

def stack_reg(o, a, fn):
    X, Y = [], []
    for e in range(o.shape[0]):
        x, y = fn(o[e], a[e]); X.append(x); Y.append(y)
    return np.concatenate(X), np.concatenate(Y)
def lsq(X, Y):
    c, *_ = np.linalg.lstsq(X, Y, rcond=None)
    r2 = 1 - ((Y - X @ c) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    return c, r2

# 1) velocity response v_{t+1} ~ a_{t-d}, v_t ; acceleration observation
print('velocity model v_{t+1} ~ a_{t-d}, v_t  (d=0 train, d=2 target): d_a, d_v, R2   | remembered theory kp50: 0.0878 0.454 ; kp25: 0.0487 0.584')
for j in range(7):
    for nm, o, a, d in [('train', otr, atr, 0), ('target', otg, atg, 2)]:
        X, Y = stack_reg(o, a, lambda oe, ae: (np.stack([ae[2 - d + 0:499 - d, j][:497 - 0] if False else ae[2 - d:499 - d, j], oe[2:499, 31 + j]], 1), oe[3:500, 31 + j]))
        c, r2 = lsq(X, Y)
        print('  j%d %-6s d_a %.4f d_v %.3f R2 %.4f' % (j, nm, c[0], c[1], r2), end='')
    print()
print('\njoint_acc observation: acc_t ~ (v_t - v_{t-1})/0.05 ; and acc_t ~ a_{t-1-d}, v_t')
for nm, o, a, d in [('train', otr, atr, 0), ('target', otg, atg, 2)]:
    j = 2
    X, Y = stack_reg(o, a, lambda oe, ae: (((oe[3:500, 31 + j] - oe[2:499, 31 + j]) / 0.05)[:, None], oe[3:500, 38 + j]))
    c, r2 = lsq(X, Y); print('  %s j2: acc vs finite-diff velocity: slope %.3f R2 %.3f' % (nm, c[0], r2))
    X, Y = stack_reg(o, a, lambda oe, ae: (np.stack([ae[2 - d:499 - d, j], oe[3:500, 31 + j], oe[2:499, 31 + j]], 1), oe[3:500, 38 + j]))
    c, r2 = lsq(X, Y); print('  %s j2: acc_t ~ a_applied_{t-1}, v_t, v_{t-1}: coef %s R2 %.3f' % (nm, c.round(3), r2))

# 2) kinematic map: one-step change of eef_pos / quats / g2c vs one-step change of joint_pos (pooled, both environments)
def dkin(oe, ae):
    return oe[1:, 10:17] - oe[:-1, 10:17], np.concatenate([oe[1:, 45:48] - oe[:-1, 45:48], oe[1:, 48:52] - oe[:-1, 48:52], oe[1:, 52:56] - oe[:-1, 52:56]], 1)
Xa, Ya = stack_reg(np.concatenate([otr, otg]), np.concatenate([atr, atg]), dkin)
Jall, r2 = lsq(Xa, Ya)
print('\nconstant Jacobian fit (all steps): R2 eef_pos', r2[:3].round(4), 'eef_quat', r2[3:7].round(3), 'eef_quat_site', r2[7:].round(3))
print('J_pos (rows x,y,z; cols joints):\n', Jall[:, :3].T.round(3))
# before-grasp check: d g2c = -d eef while cube static
def dg(oe, ae):
    m = slice(20, 70)
    return (oe[1:, 45:48] - oe[:-1, 45:48])[m], (oe[1:, 7:10] - oe[:-1, 7:10])[m]
Xg, Yg = stack_reg(otr, atr, dg); c, r2g = lsq(Xg, Yg)
print('pre-grasp: d g2c vs d eef: diag of fit', np.diag(c).round(3), 'R2', r2g.round(4))

# 3) how well does constant-velocity extrapolation predict the 2-step change of joint_pos?  dq2 ~ alpha * v_t
print('\n2-step-ahead joint displacement q_{t+2}-q_t ~ alpha*v_t (alpha in s), and ~ alpha*v_t + beta*acc_t')
for nm, o, a in [('train', otr, atr), ('target', otg, atg)]:
    al, r2a, r2fix, al2, be2, r2b = [], [], [], [], [], []
    for j in range(7):
        X, Y = stack_reg(o, a, lambda oe, ae: (oe[:498, 31 + j][:, None], oe[2:, 10 + j] - oe[:498, 10 + j]))
        c, r2 = lsq(X, Y); al.append(c[0]); r2a.append(r2)
        r2fix.append(1 - ((Y - 0.1 * X[:, 0]) ** 2).sum() / ((Y - Y.mean()) ** 2).sum())
        X, Y = stack_reg(o, a, lambda oe, ae: (np.stack([oe[:498, 31 + j], oe[:498, 38 + j]], 1), oe[2:, 10 + j] - oe[:498, 10 + j]))
        c, r2 = lsq(X, Y); al2.append(c[0]); be2.append(c[1]); r2b.append(r2)
    print(' %s alpha %s R2 %s | R2 with alpha fixed 0.10: %s' % (nm, np.round(al, 3), np.round(r2a, 3), np.round(r2fix, 3)))
    print(' %s with acc: alpha %s beta %s R2 %s' % (nm, np.round(al2, 3), np.round(be2, 4), np.round(r2b, 3)))
# 3-step horizon too (delay 2 + one step of response)
for nm, o, a in [('target', otg, atg)]:
    for h in [1, 2, 3, 4]:
        al, r2a = [], []
        for j in range(7):
            X, Y = stack_reg(o, a, lambda oe, ae: (oe[:500 - h, 31 + j][:, None], oe[h:, 10 + j] - oe[:500 - h, 10 + j]))
            c, r2 = lsq(X, Y); al.append(c[0]); r2a.append(r2)
        print(' target horizon %d steps: alpha %s R2 %s' % (h, np.round(al, 3), np.round(r2a, 3)))
```