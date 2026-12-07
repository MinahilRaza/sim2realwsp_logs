HYPOTHESIS: The 2-step action delay combined with the policy's fast feedback on joint and gripper velocities turns the training-time small alternating jitter into a sustained limit cycle of about 7 steps during handle turning (the period predicted for a velocity loop with delay 2 and the kp=30 response), which together with the weaker tracking lowers the average push, lets the posture drift, and stalls the handle near 1.09 rad for door rotations at one end of the range.

The step-by-step sequence shows a clear coordinated oscillation in the target turn phase: a0, a2, a3, a4, a5 and the gripper command cycle together with a period of about 7 steps, whereas training shows only a small period-2 flicker. A linear velocity loop v[t+1] = A·v[t] + B·a[t-2] with a = -K·v goes unstable at a frequency of 0.855 rad/step for A=0.552, i.e. a period of 7.35 steps, which matches the observed period well. Smoothing the joint_vel inputs cuts the jitter on a0 and a4, and smoothing gripper_qvel cuts it on a5 and a7, so those rate inputs are in the oscillating loops. I also worked out that force capacity is not the binding limit: a saturated joint at standstill with kp=30 can still exert about 3 times the net torque the training arm applies while turning at its normal speed. So the problem is loop dynamics rather than raw strength. Next I will measure the policy's local feedback gains (the Jacobian of the actions with respect to joint velocity, acceleration, position and gripper inputs, in physical units) on training turn-phase and reach states, and check whether the gripper channel is delayed too.

```python
def jac(obs_batch, eps=1e-4):
    # finite-difference Jacobian of the pre-clip action wrt raw observations (physical units), averaged over the batch
    base = act(obs_batch)
    J = np.zeros((8, 64))
    for k in range(64):
        o = obs_batch.copy(); o[:, k] += eps * sig[k]
        J[:, k] = ((act(o) - base) / (eps * sig[k])).mean(0)
    return J

rng = np.random.default_rng(0)
def sample_states(D, n, lo, hi, m=600, reach=False):
    O = D['obs'][:n]
    if reach:
        d = np.linalg.norm(O[..., 10:13], axis=-1); mask = (d > 0.03) & (np.abs(O[..., 13]) < 0.05) & (np.arange(500)[None] < 60)
    else:
        h = np.abs(O[..., 13]); mask = (h > lo) & (h < hi) & (O[..., 6] < 0.1)
    S = O[mask]; idx = rng.choice(len(S), size=min(m, len(S)), replace=False)
    return S[idx]

for label, S in (('TRAIN turn phase', sample_states(tr, 100, 0.3, 1.2)), ('TARGET turn phase', sample_states(tg, 20, 0.3, 1.0)), ('TRAIN reach phase', sample_states(tr, 100, 0, 0, reach=True))):
    J = jac(S)
    print('\n===', label, 'n =', len(S))
    print('d a_i / d joint_vel_j  (per rad/s), rows a0..a7:'); print(J[:, 35:42].round(1))
    print('d a_i / d joint_acc_j  (per rad/s^2):'); print(J[:, 42:49].round(2))
    print('d a_i / d joint_pos_j  (per rad):'); print(J[:, 14:21].round(1))
    print('d a / d gripper_qpos (per m):'); print(J[:, 60:62].round(0))
    print('d a / d gripper_qvel (per m/s):'); print(J[:, 62:64].round(1))

# gripper response: is the gripper command delayed in target?
for ep in (2, 6):
    print('\nep', ep, 't | train a7, gripper_qpos, qvel | target a7, gripper_qpos, qvel')
    for t in range(0, 14):
        print(t, tr['actions'][ep, t, 7].round(2), tr['obs'][ep, t, 60:62].round(4), tr['obs'][ep, t, 62:64].round(3), '|', tg['actions'][ep, t, 7].round(2), tg['obs'][ep, t, 60:62].round(4), tg['obs'][ep, t, 62:64].round(3))
```