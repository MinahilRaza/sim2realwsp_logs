HYPOTHESIS: In the target environment the damping of robot0's joint controller is roughly halved (fitted kp 50.4 unchanged, kd 7.65 instead of 14.8, damping ratio 0.54 instead of 1.04; robot1 unchanged), so robot0 moves up to 1.8 times faster for the same command and coasts 1.8 times further when the command stops, and this overshoot and oscillation knocks or drops the pot.

The second-order fit confirms the pure-damping explanation: the stiffness is the same in both environments and only robot0's kd drops, giving a steady-state speed of 0.279 rad/s per unit action instead of 0.155 and a coast distance of 0.111 s times velocity instead of 0.061 s. The failures fit this picture: in six of ten the pot ends displaced or tilted (final x down to -0.45 m, tilts above 30 degrees), and joint speeds in the hold phase are about twice the training level. The physically matching compensation is a velocity feedback on robot0's joint commands that replaces the lost damping torque: continuous-time value (14.8 - 7.65) / (50 * 0.05), about 2.9 action units per rad/s, or the step-matched form a' = 0.85*a - 1.9*v. Before choosing how to realise this in the weights I need to know how the network behaves around it. I will check how far the pre-clip outputs of robot0's arm rows exceed the clip limit in each phase (deep saturation would blunt both a row rescale and a feedback term), the joint speed ranges in both environments, the policy's own sensitivity of robot0 commands to robot0 joint velocities (a learned damping term that an input-column rescale could amplify), and the normalisation of the velocity inputs. A strongly negative diagonal in that Jacobian would favour the input-rescale route; a weak or inconsistent one would mean the damping has to be supplied by an added pathway.

```python
W = current_weights()
print('clip_obs', NORM['clip_obs'] if 'clip_obs' in NORM else NORM, )
print({k: (np.asarray(v).shape if hasattr(v, 'shape') else v) for k, v in NORM.items()})
std = np.sqrt(NORM['obs_var'] + NORM['epsilon']); mean = NORM['obs_mean']
print('robot0 joint_vel mean', mean[40:47], 'std', std[40:47])
print('robot1 joint_vel mean', mean[90:97], 'std', std[90:97])
print('robot0 joint_acc std', std[47:54])

def raw_out(Wd, obs):
    x, p0, h0, p1, h1, out = policy_forward(Wd, obs)
    return h1 @ Wd['W2'].T + Wd['b2'], x, h0, h1

O_tr = tr['obs'].reshape(-1, 119); O_tg = tg['obs'].reshape(-1, 119)
raw_tr, x_tr, h0_tr, h1_tr = raw_out(W, O_tr)
raw_tg, x_tg, h0_tg, h1_tg = raw_out(W, O_tg)
print('recomputed vs recorded actions, max abs diff train:', np.abs(np.clip(raw_tr, -1, 1) - tr['actions'].reshape(-1, 16)).max(),
      ' target:', np.abs(np.clip(raw_tg, -1, 1) - tg['actions'].reshape(-1, 16)).max())

T = np.tile(np.arange(500), 100)
def q(a, ps=(1, 5, 25, 50, 75, 95, 99)):
    return np.percentile(a, ps, axis=0)
for nm, m in [('steps 0-25 (reach)', T < 25), ('steps 25-80 (grasp/lift)', (T >= 25) & (T < 80)), ('steps 150+ (hold)', T >= 150)]:
    print('TRAIN raw pre-clip robot0 rows 0-7,', nm, ' percentiles 1,5,25,50,75,95,99')
    print(q(raw_tr[m][:, :8]).T)
    print('   frac |raw|>1:', (np.abs(raw_tr[m][:, :8]) > 1).mean(0), ' frac |raw|>2:', (np.abs(raw_tr[m][:, :8]) > 2).mean(0))

# joint speed ranges
v0_tr = tr['obs'][:, :, 40:47]; v0_tg = tg['obs'][:, :, 40:47]
print('robot0 |v| 99th pct per joint train :', np.percentile(np.abs(v0_tr), 99, axis=(0, 1)), ' max', np.abs(v0_tr).max((0, 1)))
print('robot0 |v| 99th pct per joint target:', np.percentile(np.abs(v0_tg), 99, axis=(0, 1)), ' max', np.abs(v0_tg).max((0, 1)))
print('frac of normalised inputs at clip (train/target):', (np.abs(x_tr) >= NORM['clip_obs'] - 1e-6).mean(), (np.abs(x_tg) >= NORM['clip_obs'] - 1e-6).mean())

# policy's own Jacobian d raw[0:7] / d v0[0:7] (raw units: action per rad/s), central finite differences
def vel_jac(Wd, obs, eps=0.02):
    J = np.zeros((obs.shape[0], 7, 7))
    for j in range(7):
        op = obs.copy(); om = obs.copy(); op[:, 40 + j] += eps; om[:, 40 + j] -= eps
        J[:, :, j] = (raw_out(Wd, op)[0][:, :7] - raw_out(Wd, om)[0][:, :7]) / (2 * eps)
    return J
rng = np.random.RandomState(0)
idx = rng.choice(O_tr.shape[0], 6000, replace=False)
J = vel_jac(W, O_tr[idx])
print('mean d raw_i / d v_j (rows = action joint i, cols = velocity joint j), train states:')
print(J.mean(0))
print('diag: mean', np.diagonal(J, axis1=1, axis2=2).mean(0), ' std', np.diagonal(J, axis1=1, axis2=2).std(0),
      ' frac negative', (np.diagonal(J, axis1=1, axis2=2) < 0).mean(0))
for nm, m in [('reach', T[idx] < 25), ('grasp/lift', (T[idx] >= 25) & (T[idx] < 80)), ('hold', T[idx] >= 150)]:
    print(nm, 'diag mean', np.diagonal(J[m], axis1=1, axis2=2).mean(0))
```