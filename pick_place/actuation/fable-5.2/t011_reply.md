HYPOTHESIS: The target environment delays every action by two control steps (and the arm responds about 0.71x as fast); the policy's fast feedback on finger velocity and joint velocity/acceleration, which only dithers in training, limit-cycles with this dead time, and the finger flapping it produces during the approach (plus the arm oscillation it feeds) makes the hand arrive at the carton with partly closed fingers.

The counterfactual shows where the fast fluctuation passes through the network: smoothing only the two finger-velocity inputs cuts the high-frequency part of the gripper command from 0.41 to 0.28 and, surprisingly, of the arm commands from 0.26 to 0.15; smoothing all velocity and acceleration inputs brings them to 0.20 and 0.08, while smoothing any position-type input changes nothing. So the oscillation is carried by the velocity-type inputs, with finger velocity feeding both the gripper and the arm commands. The finger moves by roughly the same amount per step for any command of a given sign, so the gripper is close to a rate-limited relay and an output-gain change on the gripper row would do little. Next I will map the gripper control law itself with counterfactual sweeps: on recorded approach states I set the finger opening and finger velocity to a grid of values and read the gripper command, in both environments' states, to see the switching line in the (opening, velocity) plane and how the delayed finger motion crosses it. If the command switches sign mainly with finger velocity (a damping term), then the loop that oscillates is the velocity feedback and the edit should target how the finger velocity is read.

```python
print('gripper_qpos stats train: mean', NORM['obs_mean'][GQ] if isinstance(NORM, dict) else None)
om = NORM['obs_mean']; osd = np.sqrt(NORM['obs_var'] + NORM['epsilon'])
print('obs_mean gripper_qpos', om[GQ], 'std', osd[GQ], '| gripper_qvel mean', om[GV], 'std', osd[GV])
print('example obs gripper qpos/qvel, train ep0 steps 0-8:')
print(np.round(obs_tr[0, :9, 60:64], 4))
print('symmetry check: corr(qpos0, -qpos1) train', np.corrcoef(obs_tr[:, :, 60].ravel(), -obs_tr[:, :, 61].ravel())[0, 1],
      ' corr(qvel0,-qvel1)', np.corrcoef(obs_tr[:, :, 62].ravel(), -obs_tr[:, :, 63].ravel())[0, 1])
print('finger vel range train:', np.percentile(obs_tr[:, :, 62], [1, 50, 99]), ' target:', np.percentile(obs_tg[:, :, 62], [1, 50, 99]))

# sweep finger opening and finger velocity on approach states (target steps 10-45, train steps 10-45)
def sweep(obs_set, gvals, vvals):
    res = np.zeros((len(gvals), len(vvals)))
    frac = np.zeros_like(res)
    for i, gg in enumerate(gvals):
        for j, vv in enumerate(vvals):
            o = obs_set.copy()
            o[:, 60] = gg; o[:, 61] = -gg; o[:, 62] = vv; o[:, 63] = -vv
            out = policy_forward(W, o)[5]
            res[i, j] = np.median(out[:, 7]); frac[i, j] = (out[:, 7] > 0).mean()
    return res, frac
gvals = [0.020, 0.025, 0.030, 0.034, 0.037, 0.039, 0.040]
vvals = [-0.06, -0.04, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04, 0.06]
S_tg = obs_tg[:, 10:45].reshape(-1, 64); S_tr = obs_tr[:20, 10:45].reshape(-1, 64)
for name, Sset in dict(TARGET_approach_states=S_tg, TRAIN_approach_states=S_tr).items():
    res, frac = sweep(Sset, gvals, vvals)
    print(f'\n{name}: median pre-clip a7 (rows: finger opening m; cols: finger velocity m/s, + = opening)')
    print('          ' + ' '.join(f'{v:+6.2f}' for v in vvals))
    for i, gg in enumerate(gvals):
        print(f'  g={gg:.3f} ' + ' '.join(f'{r:+6.2f}' for r in res[i]))
    print('  fraction of states with a7>0 (close):')
    for i, gg in enumerate(gvals):
        print(f'  g={gg:.3f} ' + ' '.join(f'{r:6.2f}' for r in frac[i]))
```